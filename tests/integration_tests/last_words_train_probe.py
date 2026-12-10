# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in LICENSE.

"""Inject software faults in actual TorchFT training and record full state."""

import faulthandler
import hashlib
import importlib.metadata
import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch_npu  # noqa: F401  # Register the accelerator before TorchTitan chooses its device module.
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer import LR_SCHEDULER, MODEL, OPTIMIZER, TRAIN_STATE
from torchtitan.components.optim import OptimizersContainer

# The baseline arm imports production code from an older checkout. Load this
# harness's state implementation explicitly without changing those imports.
_rng = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "torchtitan_npu/extensions/torchtitan/experiments/torchft/last_words/rng.py"
    )
)


def full_states(trainer):
    engine = trainer.engine
    checkpointer = engine.checkpointer
    states = {key: checkpointer.states[key] for key in (MODEL, LR_SCHEDULER, TRAIN_STATE)}
    # Read live optimizer scalars as well as sharded tensors in every arm.
    states[OPTIMIZER] = OptimizersContainer.state_dict(engine.optim.optimizers)
    if "ema" in checkpointer.states:
        states["ema"] = checkpointer.states["ema"]
    return checkpointer._flattened_model_states_sd(states)


def numerical_initial_state(trainer, *, save):
    engine = trainer.engine
    checkpointer = engine.checkpointer
    replica = engine.ft_manager.replica_id
    rank = dist.get_rank()
    root = Path(os.environ["LAST_WORDS_TEST_INITIAL_ROOT"])
    states = full_states(trainer)
    # Match the on/off schemas without requiring a pre-feature trainer to export
    # the new counter. Use actual engine and TorchFT progress for all other fields.
    progress = {**states[TRAIN_STATE].state_dict(), "last_words_num_updates": 0}
    if progress["step"] != 0:
        raise AssertionError("The shared numerical initial state must precede training")
    states[TRAIN_STATE] = progress
    manager = engine.ft_manager.manager
    states["torchft"] = manager.state_dict()
    if save and replica == 0:
        dcp.save(states, checkpoint_id=root / "model", process_group=checkpointer.pg)
    if not save:
        dcp.load(states, checkpoint_id=root / "model", process_group=checkpointer.pg)
        checkpointer.states[MODEL].load_state_dict(states)
        engine.optim.optimizers.load_state_dict(states[OPTIMIZER])
        engine.load_state_dict(states[TRAIN_STATE])
        manager.load_state_dict(states["torchft"])

    rng = _rng["RNGCheckpointState"](engine.device, rank)
    rng.capture()
    cursors = {"dataloader": trainer.dataloader, _rng["RNG_STATE"]: rng}
    cursor_path = root / f"replica-{replica}"
    if save:
        dcp.save(cursors, checkpoint_id=cursor_path, process_group=checkpointer.pg)
    else:
        dcp.load(cursors, checkpoint_id=cursor_path, process_group=checkpointer.pg)
        rng.restore()
        rng.capture()
    return rng


def digest(value):
    hasher = hashlib.sha256()

    def visit(item):
        if hasattr(item, "state_dict"):
            visit(item.state_dict())
        elif isinstance(item, DTensor):
            visit(item.to_local())
        elif isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            hasher.update(str((tensor.shape, tensor.dtype)).encode())
            hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                hasher.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif isinstance(item, bytes):
            hasher.update(item)
        else:
            hasher.update(str(item).encode())

    visit(value)
    return hasher.hexdigest()


def record(trainer, name, value):
    replica = trainer.engine.ft_manager.replica_id
    rank = torch.distributed.get_rank()
    folder = Path(os.environ["LAST_WORDS_TEST_EVIDENCE"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}-replica-{replica}-rank-{rank}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def initial_state_digest(trainer, rng):
    states = full_states(trainer)
    progress = dict(states[TRAIN_STATE].state_dict())
    # The enabled trainer adds this counter to an otherwise identical step-zero state.
    progress.pop("last_words_num_updates", None)
    states[TRAIN_STATE] = progress
    states.pop("torchft", None)
    return {
        "model": digest(states),
        "cursor": digest(trainer.dataloader.state_dict()),
        "rng": digest(rng),
        "torchft": trainer.engine.ft_manager.manager.state_dict(),
    }


def install_metrics_hook(trainer, phase):
    metrics_log = trainer.metrics_processor.log

    def metrics(step, avg_loss, max_loss, grad_norm, **kwargs):
        record(trainer, f"metrics-{phase}-step-{step}", {"loss": float(avg_loss), "grad_norm": float(grad_norm)})
        return metrics_log(step, avg_loss, max_loss, grad_norm, **kwargs)

    trainer.metrics_processor.log = metrics


def injected_step(trainer, iterator):
    phase = os.environ["LAST_WORDS_TEST_PHASE"]
    scenario = os.environ["LAST_WORDS_TEST_SCENARIO"]
    fault_step = int(os.environ.get("LAST_WORDS_TEST_FAULT_STEP", "3"))
    engine = trainer.engine
    checkpointer = engine.checkpointer
    step = engine.num_completed_steps + 1
    if not hasattr(trainer, "_last_words_test_installed"):
        import torchft._torchft as torchft_native
        from last_words_small_config import describe_model

        trainer._last_words_test_installed = True
        version = importlib.metadata.version("torchft")
        if version not in {"0.2.0", "0.2.0+preempt.2"} or hasattr(torchft_native, "LastWordsClient"):
            raise AssertionError("Expected supported TorchFT 0.2.0 without a native last-words client")
        record(
            trainer,
            f"source-{phase}",
            {
                "trainer": sys.modules[type(trainer).__module__].__file__,
                "checkpoint": sys.modules[type(checkpointer).__module__].__file__,
            },
        )
        config = trainer.config
        compile_model = getattr(config.compile, "model", None)
        record(
            trainer,
            f"execution-controls-{phase}",
            {
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "deterministic_config": config.debug.deterministic,
                "seed_config": config.debug.seed,
                "compile_backend": compile_model.backend if compile_model else None,
                "checkpoint_interval": config.checkpointer.interval,
                "checkpoint_keep_latest_k": config.checkpointer.keep_latest_k,
                "model_dimensions": describe_model(config),
                "torchft_version": version,
            },
        )
        if phase == "resume":
            live_rng = _rng["RNGCheckpointState"](engine.device, dist.get_rank())
            live_rng.capture()
            record(
                trainer,
                "loaded-resume",
                {
                    "model": digest(checkpointer._full_states()),
                    "cursor": digest(trainer.dataloader.state_dict()),
                    "rng": digest(trainer._last_words_rng_state),
                    "live_rng": digest(live_rng),
                    "progress": engine.state_dict(),
                    "next_step": step,
                },
            )
        if scenario == "numerical":
            saving = phase == "init"
            rng = numerical_initial_state(trainer, save=saving)
            name = "initial-saved" if saving else f"initial-loaded-{phase}"
            record(trainer, name, initial_state_digest(trainer, rng))
            if saving:
                trainer.close()
                dist.destroy_process_group()
                raise SystemExit(0)
        install_metrics_hook(trainer, phase)

    if phase == "fault" and step == fault_step:
        target = engine.ft_manager.replica_id == 1
        rank = torch.distributed.get_rank()
        if scenario == "emergency_save":
            checkpointer.maybe_wait_for_saving()
            evidence = Path(os.environ["LAST_WORDS_TEST_EVIDENCE"])
            record(trainer, "boundary", {"step": step - 1})
            if target and rank == 0:
                deadline = time.monotonic() + 120
                while len(list(evidence.glob("boundary-*.json"))) != 4:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Ranks did not reach injection boundary")
                    time.sleep(0.05)
                record(trainer, "injected", {"point": "boundary_process_exit", "step": step})
                os._exit(77)
            while not trainer.last_words.requested:
                time.sleep(0.05)

    def observed_data(source):
        for microbatch, batch in enumerate(source):
            # Hash the tensors actually passed into the production trainer,
            # including both MTP loss counts and routing normalization counts.
            value = digest((batch.as_input_dict(), batch.loss_token_counts, batch.routing_token_counts))
            record(trainer, f"input-step-{step}-microbatch-{microbatch}", {"batch": value})
            yield batch

    result = original(trainer, observed_data(iterator) if scenario == "numerical" else iterator)
    if phase in ("fault", "resume") and engine.num_completed_steps == step:
        record(
            trainer,
            f"completed-step-{step}",
            {
                "model": digest(checkpointer._full_states()),
                "cursor": digest(trainer.dataloader.state_dict()),
                "rng": digest(trainer._last_words_rng_state),
                "progress": engine.state_dict(),
            },
        )
    return result


def run_training():
    global original
    from torchtitan_npu.extensions.torchtitan.experiments.torchft.trainer import FaultTolerantTrainerEx
    from torchtitan_npu.train import main

    original = FaultTolerantTrainerEx.train_step
    FaultTolerantTrainerEx.train_step = injected_step
    diagnostics = os.environ.get("LAST_WORDS_TEST_FAULTHANDLER") == "1"
    if diagnostics:
        faulthandler.dump_traceback_later(90, repeat=True)
    try:
        main()
    finally:
        FaultTolerantTrainerEx.train_step = original
        if diagnostics:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    run_training()
