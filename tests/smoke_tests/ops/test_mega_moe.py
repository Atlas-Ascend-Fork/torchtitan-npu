# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU smoke tests: MegaMoE forward/backward precision and torch.compile.

The worker ``mega_moe_ep_worker.py`` runs ``torchtitan_npu::npu_mega_moe`` with
the stock weight layouts on EP ranks, compares the forward and every routed and
shared gradient with a float64 dense reference, and checks that a
``torch.compile`` run of the same call matches the eager run.

The worker needs A3. Deterministic execution is enabled before HCCL is created
(``HCCL_DETERMINISTIC``, ``CLOSE_MATMUL_K_SHIFT``) and the worker requires a
bit-identical repeated forward+backward.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch_npu

pytestmark = pytest.mark.smoke

_EP_SIZE = int(os.environ.get("MEGA_MOE_SMOKE_EP", "4"))
_WORKER = Path(__file__).with_name("mega_moe_ep_worker.py")


def test_forward_backward_and_compile_match_reference():
    if torch.npu.device_count() < _EP_SIZE:
        pytest.skip(f"needs {_EP_SIZE} visible NPUs")

    env = os.environ.copy()
    # Fixed HCCL reduction order and matmul K-shift before the communicator is
    # created; the worker also calls torch.use_deterministic_algorithms(True).
    env["HCCL_DETERMINISTIC"] = "true"
    env["CLOSE_MATMUL_K_SHIFT"] = "1"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={_EP_SIZE}",
            str(_WORKER),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    if result.stdout:
        print(result.stdout)
    assert result.returncode == 0, (
        f"ep{_EP_SIZE} worker failed\n"
        f"stdout:\n{result.stdout[-6000:]}\n"
        f"stderr:\n{result.stderr[-8000:]}"
    )
