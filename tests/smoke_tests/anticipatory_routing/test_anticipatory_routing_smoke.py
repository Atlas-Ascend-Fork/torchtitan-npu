# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU recovery smoke covering loss spike detection, rollback and route replay."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke
logger = logging.getLogger(__name__)
_THIS_FILE = Path(__file__).resolve()
_NO_NPU_EXIT_CODE = 77
_WORLD_SIZE = 1


def test_loss_spike_rollback_and_route_replay(tmp_path):
    root = _THIS_FILE.parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    probe = subprocess.run(
        [sys.executable, str(_THIS_FILE), "--probe"],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if probe.returncode == _NO_NPU_EXIT_CODE:
        pytest.skip(probe.stderr.strip() or "Ascend NPU is required")
    assert probe.returncode == 0, probe.stdout + probe.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={_WORLD_SIZE}",
            "--max-restarts=0",
            str(_THIS_FILE),
            "--worker",
            str(tmp_path),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=360,
    )
    if result.returncode == _NO_NPU_EXIT_CODE:
        pytest.skip(result.stderr.strip() or "isolated anticipatory routing worker has no available Ascend NPU")
    assert result.returncode == 0, (
        f"isolated anticipatory routing worker failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _probe():
    try:
        import torch
        import torch_npu  # noqa: F401
    except (ImportError, OSError, RuntimeError) as error:
        logger.warning("Ascend NPU runtime is unavailable: %s", error)
        return _NO_NPU_EXIT_CODE
    if not torch.npu.is_available() or torch.npu.device_count() < _WORLD_SIZE:
        logger.warning("Anticipatory routing smoke requires an available Ascend NPU")
        return _NO_NPU_EXIT_CODE
    return 0


def _worker(folder):
    from contextlib import nullcontext
    from copy import deepcopy
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    import torch.nn.functional as F
    import torch_npu  # noqa: F401

    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])

    from torchtitan.components.checkpointer import DATALOADER, LR_SCHEDULER, MODEL, OPTIMIZER, TRAIN_STATE
    from torchtitan.components.data.types import TrainingMicrobatch
    from torchtitan.components.optim import Optim
    from torchtitan.models.common.activation import Sigmoid
    from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
    from torchtitan.models.common.moe import TokenChoiceTopKRouter

    from torchtitan_npu.extensions.experiment.anticipatory_routing.cache import RoutingMode
    from torchtitan_npu.extensions.experiment.anticipatory_routing.config import AnticipatoryRoutingConfig
    from torchtitan_npu.extensions.experiment.anticipatory_routing.detector import LossSpikeDetector
    from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import AnticipatorySchedule, Phase
    from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx, TrainingEngineEx

    class Microbatch(TrainingMicrobatch):
        def __init__(self, inputs, labels):
            self.inputs, self.labels = inputs, labels
            self.loss_token_counts = torch.tensor(1)
            self.routing_token_counts = torch.tensor([1])

        def as_input_dict(self):
            return {"input": self.inputs, "labels": self.labels}

    class Loader:
        def __init__(self):
            self.position = 0
            self.injected = set()

        def __iter__(self):
            for index in range(self.position, 24):
                self.position = index + 1
                # Independent CPU storage, distinguishable at every microbatch.
                inputs = torch.tensor([[[index + 1.0, float(rank)]]])
                target = 0
                if rank == 0 and index in (10, 11) and index not in self.injected:
                    target = 1
                    self.injected.add(index)
                yield Microbatch(inputs, torch.tensor([[target]]))

        def state_dict(self):
            return {"position": self.position}

        def load_state_dict(self, state):
            self.position = state["position"]
            # Fault injection is once per process, not restored with dataset position.

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.routers = torch.nn.ModuleList()
            for _ in range(2):
                router = TokenChoiceTopKRouter.Config(
                    num_experts=2,
                    top_k=1,
                    gate=HiMidLoLinear.Config(in_features=2, out_features=2),
                    score_func=Sigmoid.Config(),
                    route_norm=False,
                    route_scale=1.0,
                ).build()
                router.gate = torch.nn.Identity()
                self.routers.append(router)
            self.experts = torch.nn.Parameter(torch.tensor([[4.0, -4.0], [3.0, -3.0]]))
            self.register_buffer("counter", torch.zeros(()))
            self.recorded = {}
            self.replayed = []
            self.trained = []

        def preprocess_inputs(self, batch, **kwargs):
            return batch["input"], batch["labels"], {}, {}

        def forward(self, x):
            self.counter.add_(1)
            index = int(x[0, 0, 0].item()) - 1
            output = 0
            for layer, router in enumerate(self.routers):
                cache = schedule.cache
                choice = (index + layer + rank) % 2
                if cache.mode is RoutingMode.REPLAY:
                    choice = 1 - choice  # Force live top-k to disagree with captured IDs.
                logits = torch.tensor([[[5.0, 0.0] if choice == 0 else [0.0, 5.0]]], device=x.device)
                scores, ids, _ = router(logits.reshape(-1, 2))
                key = (index, layer)
                if cache.mode is RoutingMode.CAPTURE:
                    self.recorded[key] = (x.detach().cpu().clone(), ids.detach().cpu().clone())
                elif cache.mode is RoutingMode.REPLAY:
                    expected_x, expected_ids = self.recorded[key]
                    torch.testing.assert_close(x.cpu(), expected_x, rtol=0, atol=0)
                    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
                    self.replayed.append(key)
                # Actual returned IDs select trainable expert logits.
                output = output + (self.experts[ids] * scores.unsqueeze(-1)).sum(-2)
            if torch.is_grad_enabled():
                self.trained.append((index, cache.mode))
            return (output / 2).unsqueeze(0)

    class Scheduler(torch.optim.lr_scheduler.StepLR):
        def get_metrics(self):
            return {"lr": self.get_last_lr()[0]}

    trainer = object.__new__(TrainerEx)
    runtime = trainer.engine = object.__new__(TrainingEngineEx)
    runtime.device = torch.device(f"npu:{local_rank}")
    runtime.num_completed_steps = runtime.ntokens_seen = 0
    model = Model().to(runtime.device)
    runtime.model_parts = [model]
    trainer.dataloader = Loader()
    trainer.gradient_accumulation_steps = runtime.num_accumulation_steps = 2
    trainer.num_pp_microbatches = 1
    trainer.config = runtime.config = SimpleNamespace(
        anticipatory=AnticipatoryRoutingConfig(
            enable=True,
            delay_steps=2,
            active_steps=2,
            detector=LossSpikeDetector.Config(warmup_steps=4),
        ),
        training=SimpleNamespace(
            steps=10,
            disable_cuda_graphs=True,
            max_context_length=1,
            num_tokens_per_microbatch_per_dp_rank=1,
            preprocess_microbatch_groups_lazily=False,
        ),
        checkpointer=SimpleNamespace(interval=2, keep_latest_k=0),
        parallelism=SimpleNamespace(),
        debug=SimpleNamespace(spmd_typechecking=False),
        optim=Optim.Config(max_norm=100.0),
    )
    runtime.parallelism_context = SimpleNamespace(
        pp_enabled=False,
        dp_enabled=False,
        ep_enabled=False,
        dp_cp_enabled=False,
        dp_replicate_enabled=False,
        cp=1,
        get_optional_mesh=lambda name: None,
        activate_spmd=lambda **kwargs: nullcontext(),
    )
    trainer.metrics_processor = SimpleNamespace(
        step_last_log=-1,
        ntokens_since_last_log=0,
        data_loading_times=[],
        should_log=lambda step: False,
    )
    runtime.sdc_replayer = runtime._sdc = None
    runtime.garbage_collector = SimpleNamespace(run=lambda step: None)
    runtime._cuda_graph_per_microbatch_group_enabled = False
    runtime.max_num_documents = None
    runtime.preprocess_inputs_kwargs = {}
    runtime._run_forward_backward = lambda groups, tokens: runtime._forward_backward_body(
        groups, tokens, defer_fsdp_gradient_reduction=False
    )
    optim = runtime.optim = object.__new__(Optim)
    optim.config = trainer.config.optim
    optim.parallelism_context = runtime.parallelism_context
    optim.parameters = list(model.parameters())
    optim.pp_has_last_stage = True
    optim.optimizers = torch.optim.SGD(optim.parameters, lr=1e-4, momentum=0.9)
    optim.lr_schedulers = Scheduler(optim.optimizers, step_size=1, gamma=0.99)
    optim.ema = None
    optim._is_first_step_call = True
    optim.gradient_clipper = optim.config.gradient_clipper.build()
    optim._run_update = optim._update
    runtime.loss_fn = lambda pred, labels, *, global_loss_token_counts: (
        F.cross_entropy(pred.flatten(0, 1), labels.flatten(), reduction="sum") / global_loss_token_counts,
        {},
    )

    class DiskCheckpoint:
        """DCP adapter with upstream flat model keys and resumable training state."""

        def __init__(self):
            self.folder = folder
            self.states = {MODEL: model}
            self.saved = []
            self.loaded = []

        def maybe_wait_for_staging(self):
            pass

        def maybe_wait_for_saving(self):
            pass

        def payload(self):
            state = dict(model.state_dict())
            state.update(
                {
                    OPTIMIZER: runtime.optim.optimizers.state_dict(),
                    LR_SCHEDULER: runtime.optim.lr_schedulers.state_dict(),
                    DATALOADER: trainer.dataloader.state_dict(),
                    TRAIN_STATE: {"step": runtime.num_completed_steps, "ntokens_seen": runtime.ntokens_seen},
                }
            )
            return state

        def save(self, curr_step, last_step=False):
            dcp.save(self.payload(), checkpoint_id=str(Path(folder) / f"step-{curr_step}"))
            self.saved.append(curr_step)
            return True

        def load(self, *, step):
            state = deepcopy(self.payload())
            dcp.load(state, checkpoint_id=str(Path(folder) / f"step-{step}"))
            model.load_state_dict({key: state[key] for key in model.state_dict()})
            runtime.optim.optimizers.load_state_dict(state[OPTIMIZER])
            runtime.optim.lr_schedulers.load_state_dict(state[LR_SCHEDULER])
            trainer.dataloader.load_state_dict(state[DATALOADER])
            runtime.num_completed_steps = state[TRAIN_STATE]["step"]
            runtime.ntokens_seen = state[TRAIN_STATE]["ntokens_seen"]
            torch.testing.assert_close(self.payload(), state, rtol=0, atol=0)
            self.loaded.append(step)
            return True

    runtime.checkpointer = DiskCheckpoint()
    trainer.anticipatory_schedule = AnticipatorySchedule(trainer)
    runtime.anticipatory_schedule = trainer.anticipatory_schedule
    engine, schedule = trainer.anticipatory_schedule.engine, trainer.anticipatory_schedule
    stream = trainer.microbatch_generator(trainer.dataloader)
    transitions, blocked = [], []
    for _ in range(14):  # Bounded even if rollback regresses into a loop.
        if runtime.num_completed_steps >= 10:
            break
        trainer.train_step(stream)
        transitions.append((runtime.num_completed_steps, schedule.phase, len(schedule._queue)))
        if runtime.num_completed_steps == 4 and runtime.checkpointer.loaded:
            assert model.counter.item() == 8  # WARMUP buffer changes were restored.
            assert runtime.ntokens_seen == 8
            assert runtime.optim.lr_schedulers.last_epoch == 4
            assert trainer.dataloader.position == 12
            for entry in schedule._queue:
                assert all(batch.labels.device.type == "cpu" for batch in entry.microbatches)
                assert all(ids.device.type == "npu" for slot in entry.slots for ids in slot.values())
        if engine.suppress_checkpoint_saves:
            assert not runtime.checkpointer.save(runtime.num_completed_steps)
            blocked.append(runtime.num_completed_steps)
        elif runtime.num_completed_steps % 2 == 0:
            assert runtime.checkpointer.save(runtime.num_completed_steps, last_step=runtime.num_completed_steps == 10)

    torch.npu.synchronize()
    assert runtime.num_completed_steps == 10
    assert runtime.checkpointer.loaded == [4]
    assert runtime.checkpointer.saved == [2, 4, 8, 10]
    assert blocked == [4, 5, 6, 7]
    assert transitions[5:10] == [
        (4, Phase.ACTIVE, 2),
        (5, Phase.ACTIVE, 2),
        (6, Phase.DRAIN, 2),
        (7, Phase.DRAIN, 1),
        (8, Phase.NORMAL, 0),
    ]
    assert [i for i, _ in model.trained] == list(range(12)) + list(range(8, 20))
    assert [mode for _, mode in model.trained[12:]] == [RoutingMode.REPLAY] * 8 + [RoutingMode.OFF] * 4
    assert model.replayed == [(i, layer) for i in range(8, 16) for layer in range(2)]
    assert len(model.recorded) == len(model.replayed)
    assert model.counter.item() == runtime.ntokens_seen == 20
    assert runtime.optim.lr_schedulers.last_epoch == 10
    assert schedule._num_rollbacks == 1 and not schedule._queue
    assert schedule.cache.mode is RoutingMode.OFF
    assert not engine.failed and not engine.suppress_checkpoint_saves
    logger.info("Anticipatory routing smoke passed: loss spike -> rollback -> WARMUP -> ACTIVE -> DRAIN -> NORMAL")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        raise SystemExit(_probe())
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("Usage: test_anticipatory_routing_smoke.py --worker CHECKPOINT_DIR")
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        assert dist.get_world_size() == _WORLD_SIZE
        raise SystemExit(_worker(sys.argv[2]))
    finally:
        dist.destroy_process_group()
