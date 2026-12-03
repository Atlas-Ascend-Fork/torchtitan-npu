# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Native DeepSeek-V4 integration configurations for loss, recovery, and SMLA."""

from torchtitan.components.optim import AdamW
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_npu.config import CompileConfig, ModelCompileConfig, OptimizerConfig
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel


def dsv4_anticipatory_recovery():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(data_parallel_shard_degree=1, expert_parallel_degree=1),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=256,
    )
    config.training.steps = 10
    config.training.disable_cuda_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 256
    config.training.num_tokens_per_train_step = 256
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.optim.optimizer.optimizers = [AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)]
    config.debug.seed = 42
    config.checkpointer = CheckpointManager.Config(interval=2, keep_latest_k=0, last_save_model_only=False)
    config.anticipatory.enable = True
    config.anticipatory.delay_steps = 1
    config.anticipatory.active_steps = 2
    config.anticipatory.max_rollbacks = 1
    config.anticipatory.detector.warmup_steps = 4
    return config


def _golden_config(parallelism: ParallelismConfig):
    config = deepseek_v4_debugmodel(
        parallelism=parallelism,
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.training.steps = 30
    config.training.num_tokens_per_train_step = 4096
    config.optim.lr_scheduler.total_steps = 100
    config.debug.seed = 42
    config.debug.deterministic = True
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = "tb"
    # Golden runs intentionally use the original AdamW reference optimizer.
    config.optim.optimizer = OptimizerConfig(
        optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, betas=(0.9, 0.95), eps=1e-6)]
    )
    return config


def dsv4_golden_1rank():
    return _golden_config(ParallelismConfig(
        data_parallel_shard_degree=1, expert_parallel_degree=1, fsdp_reshard_after_forward="always"
    ))


def dsv4_golden_ep2_fsdp2():
    return _golden_config(ParallelismConfig(
        data_parallel_shard_degree=2, expert_parallel_degree=2, fsdp_reshard_after_forward="always"
    ))


def _smla_config(*, expert_parallel_degree: int):
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=expert_parallel_degree,
            expert_parallel_degree=expert_parallel_degree,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.training.steps = 1
    config.training.disable_cuda_graphs = True
    config.training.num_tokens_per_train_step = 4096
    config.compile = CompileConfig(components=[], model=ModelCompileConfig(backend="aot_eager"))
    config.override.imports = [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.common.rope.asc_complex",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        (
            "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
            {"num_heads": 16, "index_num_heads": 8},
        ),
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.common.token_dispatcher.asc",
    ]
    for layer in config.model.layers:
        # The Ascend indexer owns the objective on this path.
        layer.attention.inner_attention.aux_loss = None
    return config


def dsv4_smla_1rank_aot_eager():
    return _smla_config(expert_parallel_degree=1)


def dsv4_smla_ep2_fsdp2():
    return _smla_config(expert_parallel_degree=2)
