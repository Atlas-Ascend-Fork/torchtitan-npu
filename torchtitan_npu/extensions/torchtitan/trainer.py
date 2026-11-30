# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# ``CheckpointManager`` installs its upstream replacement at import time; keep
# this import before the remaining extension dependencies.
# ruff: noqa: I001
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from torchtitan.config import derive
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.tools.logging import logger
from torchtitan.trainer import Trainer

from torchtitan_npu.config import manager as config_manager
from torchtitan_npu.config.configs import (
    ExtensionConfig,
    OptimizerConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan_npu.config.converters import TrainerConfigConverter
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.extensions.components.sdc import SDC
from torchtitan_npu.extensions.experiment.anticipatory_routing.config import (
    AnticipatoryRoutingConfig,
    validate_anticipatory_config,
)
from torchtitan_npu.extensions.experiment.anticipatory_routing.router import configure_router_override
from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import AnticipatorySchedule

from .tools.profiler import CANNProfiler
from .distributed.cp_exchange import install as install_cp_exchange
from .distributed.expert_replication import shard_experts_across_replicas

if TYPE_CHECKING:
    from torchtitan_npu.extensions.cpu_offload.activation_offload import ActivationBoundaryOffload


def set_allow_hf32(allow: bool) -> None:
    """Set HF32 consistently on the NPU math backends."""

    import torch_npu

    torch_npu.npu.matmul.allow_hf32 = allow
    torch_npu.npu.conv.allow_hf32 = allow
    torch_npu.npu.aclnn.allow_hf32 = allow


class TrainerEx(Trainer):
    """Base trainer for NPU-specific training features."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        extension: ExtensionConfig = field(default_factory=ExtensionConfig)
        optimizer: OptimizerConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=OptimizerConfig,
        )
        checkpoint: CheckpointManager.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=CheckpointManager.Config,
        )
        profiler: CANNProfiler.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=CANNProfiler.Config,
        )
        training: TrainingConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=TrainingConfig,
        )
        parallelism: ParallelismConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=ParallelismConfig,
        )
        sdc: SDC.Config = field(default_factory=SDC.Config)
        anticipatory: AnticipatoryRoutingConfig = field(default_factory=AnticipatoryRoutingConfig)

        def __post_init__(self) -> None:
            # ``slots=True`` dataclasses are recreated by the decorator, so a
            # zero-argument ``super()`` can retain the pre-decoration class cell.
            Trainer.Config.__post_init__(self)
            # Single switch: ``--training.enable-cpu-offload`` drives both the
            # FSDP offload policy (read by parallelize) and, through this
            # carrier field, the optimizer-container selection in the
            # swap_optimizer override branch (applied inside Trainer.__init__).
            # Only our OptimizerConfig carries the _cpu_offload carrier
            # field; upstream containers (e.g. TorchFT) do not.
            if hasattr(self.optimizer, "_cpu_offload"):
                self.optimizer._cpu_offload = self.training.enable_cpu_offload
            self._post_init_optimizer()
            validate_anticipatory_config(self)
            if self.parallelism.extensions.disable_expert_replication:
                from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig

                if self.model_spec is None or self.model_spec.name not in ("deepseek_v4", "deepseek_v4_1"):
                    raise ValueError("disable_expert_replication currently requires DeepSeek-V4 or DeepSeek-V4.1")
                if (
                    isinstance(self.optimizer, OptimizerConfig)
                    and self.optimizer.name == "Muon"
                    and self.optimizer.muon_enable_hsdp_replica_dedup
                ):
                    raise ValueError("disable_expert_replication is incompatible with muon_enable_hsdp_replica_dedup")
                if isinstance(self.compile, GraphTrainerCompileConfig):
                    raise ValueError("disable_expert_replication is not supported by GraphTrainer")

        def _post_init_optimizer(self) -> None:
            self.optimizer.materialize()
            if self.optimizer.name == "Muon" and (
                self.parallelism.tensor_parallel_degree > 1 or self.parallelism.pipeline_parallel_degree > 1
            ):
                raise ValueError(
                    "DeepSeek-V4 DistMuon requires "
                    "tensor_parallel_degree=1 and pipeline_parallel_degree=1; "
                    "TP _StridedShard and PP stage-local parameter groups are not admitted yet"
                )

    def _carve_grad_slots(self, pool) -> None:
        """Pre-carve one pinned D2H gradient slot per offloaded FSDP param.

        The slots are carved from the same chunk pool as the parameters
        and stashed on each ``FSDPParam`` (``_pooled_grad_dest``), so they
        live with the model. Parameters that never use a slot are skipped:
        frozen parameters (no gradient) and parameters whose backward runs
        the synchronous fallback (post-accumulate hooks installed). The
        D2H gradient is the reduce-scatter shard, so the slot shape is the
        unpadded ``sharded_size``; on any shape or dtype mismatch the
        gradient offload path falls back to the original
        ``.to(non_blocking=True)`` allocation.
        """
        from torch.distributed.fsdp._fully_shard._fsdp_state import (
            _get_module_fsdp_state,
        )

        seen: set[int] = set()
        for model in self.model_parts:
            for module in model.modules():
                state = _get_module_fsdp_state(module)
                if state is None or id(state) in seen:
                    continue
                seen.add(id(state))
                for group in state._fsdp_param_groups:
                    for fsdp_param in group.fsdp_params:
                        sharded = fsdp_param.sharded_param
                        if (
                            not (fsdp_param.offload_to_cpu and fsdp_param.pin_memory)
                            or sharded is None
                            or not sharded.requires_grad
                            or getattr(sharded, "_post_accumulate_grad_hooks", None)
                        ):
                            continue
                        fsdp_param._pooled_grad_dest = pool.allocate(  # pyrefly: ignore [missing-attribute]
                            tuple(fsdp_param.sharded_size), sharded.dtype
                        )

    def __init__(self, config: Config):
        # CPU affinity early phase: bind main and every existing thread to
        # this rank's device domain BEFORE the quantization converter, the
        # pinned pools, and upstream Trainer.__init__ (model, DeepEP-dedicated
        # HCCL group) allocate memory — first-touch locality, and native
        # binding stays off so born threads inherit the domain.
        from torchtitan_npu.extensions.affinity import AffinityExtension

        self.affinity: AffinityExtension | None = AffinityExtension.early_start()

        # Boundary for run-wide switches: a constructed-but-never-built config must not patch
        # anything, and a later run in this process must not inherit this one's bound -- at the
        # default degree `install` revokes it and the exchange falls back to the flat collective.
        install_cp_exchange(config.parallelism.extensions.context_parallel_intra_degree)
        if config.parallelism.extensions.disable_expert_replication:
            config = copy(config)
            assert config.model_spec is not None
            config.model_spec = replace(
                config.model_spec,
                parallelize_fn=partial(config.model_spec.parallelize_fn, decoder_fsdp=shard_experts_across_replicas),
            )
        quantization_config = config.extension.quantization
        if (
            quantization_config.all_to_all_quant_format is not None
            and not quantization_config.enable_quantized_training
        ):
            quantization_config.validate()
        if quantization_config.enable_quantized_training:
            from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

            logger.info(
                "Applying TorchAO-NPU quantization recipe=%s before Trainer initialization",
                quantization_config.recipe,
            )
            model_compile_enabled = config.compile.enable and "model" in config.compile.components
            config.model_spec = apply_quantization_converter(
                config.model_spec,
                quantization_config,
                model_compile_enabled=model_compile_enabled,
                override_config=config.override,
            )

        set_allow_hf32(config.training.extension.allow_hf32)
        # Both parent initialization paths apply overrides before building the model.
        configure_router_override(config)
        if getattr(config.training, "enable_cpu_offload", False):
            # CPU DTensor parameters need NPU-side initialization during
            # model materialization: Module._init_param fires inside
            # init_weights (after parallelize_fn applies the offload
            # policy), which is earlier than the optimizer container
            # exists. Without CPU offload the module is never imported.
            from torchtitan_npu.patches.torch_npu import cpu_dtensor_init

            cpu_dtensor_init.install()
            if hasattr(config.optimizer, "_cpu_offload"):
                # Default the optimizer container to NPU-resident state so
                # ``--training.enable-cpu-offload`` works without listing an
                # optimizer override; a listed ``swap_optimizer`` (applied
                # inside Trainer.__init__) re-derives to the CPU-canonical-
                # state container, keeping optimizer-state offload opt-in.
                # Deriving here rather than in Config.__post_init__ keeps
                # config rebuilds (dataclasses.replace) on the plain schema,
                # and materialize() has already baked the Muon profile into
                # upstream param-group fields; the carrier-field guard keeps
                # foreign schemas (e.g. TorchFT) on their own containers.
                from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
                    HostSparseOptimizersContainer,
                )
                from torchtitan_npu.override.common.optimizer import (
                    CpuOffloadHostSparseNpuStateOptimizersContainer,
                    CpuOffloadNpuStateOptimizersContainer,
                )

                target = CpuOffloadNpuStateOptimizersContainer.Config
                if isinstance(config.optimizer, HostSparseOptimizersContainer.Config):
                    # HostSparse schemas carry the carrier through
                    # OptimizerConfig; deriving them to the plain container
                    # would silently drop the sparse-table lifecycle.
                    target = CpuOffloadHostSparseNpuStateOptimizersContainer.Config
                config = copy(config)
                # pyrefly: ignore [bad-argument-type, bad-assignment]
                config.optimizer = derive(config.optimizer, target)

            # Carve the per-parameter pins (to_empty()'s _apply ->
            # reset_sharded_param pins the offloaded shards there, before
            # the optimizer is built) and the per-parameter D2H gradient
            # slots from one flat pool of power-of-two chunks, defeating
            # the host pinned allocator's per-request size-class rounding.
            # Ownership follows the carved tensors: chunks stay alive via
            # the parameters and gradient slots, so they are released with
            # the model and a rebuilt Trainer does not accumulate pools.
            from torchtitan_npu.extensions.cpu_offload.pinned_pool import (
                PinnedFlatPool,
            )

            pool = PinnedFlatPool("fsdp-offload")
            with pool.pinned_pin_window():
                super().__init__(config)
            self._carve_grad_slots(pool)
        else:
            super().__init__(config)
        self._sdc = config.sdc.build(
            trainer_config=config,
            model_parts=self.model_parts,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
        )
        if getattr(config.training, "enable_cpu_offload", False):
            from torchtitan_npu.override.common.optimizer import CpuOffloadOptimizersContainer

            if not isinstance(self.optimizers, CpuOffloadOptimizersContainer):
                raise ValueError(
                    "--training.enable-cpu-offload requires a CPU-offload optimizer "
                    "container, and this optimizer schema does not carry the NPU "
                    "offload carrier field, so no CPU-offload container can be "
                    "derived for it automatically"
                )

        self.anticipatory_schedule = AnticipatorySchedule(self) if config.anticipatory.enable else None

        self.activation_offload: ActivationBoundaryOffload | None = None
        if getattr(config.training, "enable_activation_offload", False):
            from torchtitan_npu.extensions.cpu_offload import activation_offload

            if not isinstance(config.activation_checkpoint, FullAC.Config):
                raise ValueError("--training.enable-activation-offload requires eager FullAC activation checkpointing")
            if config.parallelism.pipeline_parallel_degree > 1:
                raise ValueError("--training.enable-activation-offload does not support pipeline parallelism")
            if config.compile.enable:
                raise ValueError("--training.enable-activation-offload requires eager execution")
            self.activation_offload = activation_offload.ActivationBoundaryOffload(
                min_tensor_bytes=config.training.activation_offload_min_bytes,
            )
            self.activation_offload.install(self.model_parts)

        # CPU affinity final phase: every runtime thread it manages (acl /
        # release / watchdog / CANN internals) is born by now, so binding
        # here cannot propagate a narrow mask to threads that do not exist
        # yet. Later arrivals are healed by the daemon. When the early phase
        # ran, this rebinds precisely on top of the domain-wide first-touch
        # bind; mode 1 keeps the early bind as its final state.
        if self.affinity is None:
            from torchtitan_npu.extensions.affinity import AffinityExtension

            self.affinity = AffinityExtension.start()
        else:
            self.affinity = self.affinity.finalize()

    def forward_backward_step(self, *args: Any, **kwargs: Any) -> Any:
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.prepare_microbatch()
        activation_offload = getattr(self, "activation_offload", None)
        if activation_offload is None:
            result = super().forward_backward_step(*args, **kwargs)
        else:
            with activation_offload.microbatch():
                result = super().forward_backward_step(*args, **kwargs)
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.accumulate_microbatch_loss(result)
        # Advancing SDC state after a failed or partial step would corrupt its
        # accumulation window, so post-processing is intentionally success-only.
        self._sdc.finalize_sdc_step()
        return result

    def train_step(self, data_iterator):
        if self.anticipatory_schedule is not None:
            with self.anticipatory_schedule.training_step_context(data_iterator) as batches:
                return super().train_step(self.step_batches(batches))
        return super().train_step(self.step_batches(data_iterator))

    def step_batches(self, batches):
        """Adapt this step's batches after any anticipatory scheduling."""
        return batches

    def batch_generator(self, data_iterable):
        if self.anticipatory_schedule is not None:
            if data_iterable is not self.dataloader:
                raise ValueError("Anticipatory mode requires the trainer's own resumable dataloader")
            return self.anticipatory_schedule.data
        return super().batch_generator(data_iterable)

    def close(self) -> None:
        activation_offload = getattr(self, "activation_offload", None)
        if activation_offload is not None:
            activation_offload.close()
        super().close()
        affinity = getattr(self, "affinity", None)
        if affinity is not None:
            affinity.stop()
        # ``train.py`` calls ``trainer.close()`` on both the normal and the
        # exception path; give optimizer containers (e.g. the CPU-offload
        # runtime owner) a chance to release their resources there.
        optimizers = getattr(self, "optimizers", None)
        if optimizers is not None and hasattr(optimizers, "close"):
            optimizers.close()


config_manager.register_config_converter(
    Trainer.Config,
    TrainerConfigConverter(
        target_type=TrainerEx.Config,
        component_types={
            "optimizer": OptimizerConfig,
            "checkpoint": CheckpointManager.Config,
            "profiler": CANNProfiler.Config,
            "training": TrainingConfig,
            "parallelism": ParallelismConfig,
        },
    ),
)
