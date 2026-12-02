#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in EMA checkpoint coverage, gated while native NPU EMA is unsupported."""

from pathlib import Path

import torch.distributed.checkpoint as dcp

from tests.integration_tests import OverrideDefinitions

_EMA_CHECKPOINT_PREFIX = "ema_optimizer."


def build_ema_test_list() -> list[OverrideDefinitions]:
    """Keep the EMA case behind the runner's existing migration gate."""

    return [
        OverrideDefinitions(
            env_vars={
                "MODULE": "tests.integration_tests.v4_optional_recipes",
                "CONFIG": "dsv4_ema_ep2_fsdp2",
            },
            test_descr="DeepSeek-V4 EMA EP2/FSDP2 CPU-offload checkpoint smoke",
            test_name="dsv4_ema_ep2_fsdp2",
            ngpu=2,
            expected_steps=((1, 2),),
            check_loss=False,
            verify_ema_checkpoint=True,
            skip_reason="EMA migration is pending",
        )
    ]


def assert_ema_checkpoint_written(test_run_dir: Path) -> None:
    """Assert that the latest complete DCP checkpoint contains EMA state."""

    checkpoint_root = test_run_dir / "checkpoint"
    checkpoint_dirs = sorted(
        path
        for path in checkpoint_root.glob("step-*")
        if path.is_dir() and (path / ".metadata").is_file()
    )
    if not checkpoint_dirs:
        raise AssertionError(f"EMA smoke did not write a complete DCP checkpoint under {checkpoint_root}")

    checkpoint_dir = checkpoint_dirs[-1]
    metadata = dcp.FileSystemReader(checkpoint_dir).read_metadata()
    if not any(key.startswith(_EMA_CHECKPOINT_PREFIX) for key in metadata.state_dict_metadata):
        raise AssertionError(f"EMA state ({_EMA_CHECKPOINT_PREFIX}*) is missing from DCP checkpoint {checkpoint_dir}")
