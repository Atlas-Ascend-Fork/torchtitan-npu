# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Ascend NPU 0-numel EMA shard patch."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torchtitan.components.optim.ema as upstream_ema
import torchtitan.distributed.utils as upstream_dist_utils

_PATCH_PATH = Path(__file__).resolve().parents[4] / "torchtitan_npu" / "patches" / "torch_npu" / "ema_empty_shard.py"


class _FakeLocalTensor:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._local = tensor


@pytest.fixture
def ema_patch(monkeypatch):
    """Load the patch in isolation without mutating real upstream EMA or importing NPU hooks."""
    calls: list[tuple[str, object]] = []
    available = {"value": False}

    class _FakeEMA:
        def __init__(self, offload_to_cpu: bool = False) -> None:
            self.offload_to_cpu = offload_to_cpu

        def _update_group(self, ema_opt, tensors, decays) -> None:
            calls.append(("group", (tensors, decays)))

        def _update_offloaded(self, params, ema_params, decay) -> None:
            calls.append(("offloaded", (params, ema_params, decay)))

    fake_torch_npu = types.ModuleType("torch_npu")
    fake_torch_npu.__dict__["npu"] = types.SimpleNamespace(is_available=lambda: available["value"])
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(upstream_ema, "EMA", _FakeEMA)
    monkeypatch.setattr(
        upstream_dist_utils,
        "get_local_tensor",
        lambda t: t._local if isinstance(t, _FakeLocalTensor) else t,
    )

    spec = importlib.util.spec_from_file_location("ema_empty_shard_test", _PATCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, _FakeEMA, available, calls


def test_apply_respects_npu_availability(ema_patch) -> None:
    module, fake_ema, available, _ = ema_patch
    assert fake_ema._update_group is module._original_update_group
    assert fake_ema._update_offloaded is module._original_update_offloaded

    available["value"] = True
    module.apply()
    assert fake_ema._update_group is module._patched_update_group
    assert fake_ema._update_offloaded is module._patched_update_offloaded


def test_update_filters_empty_shards_and_preserves_untracked_error(ema_patch) -> None:
    module, fake_ema, available, calls = ema_patch
    available["value"] = True
    module.apply()

    # Resident path: filter 0-numel shards, short-circuit all-empty, pass through untracked.
    ema = fake_ema(offload_to_cpu=False)
    non_empty = _FakeLocalTensor(torch.ones(2))
    empty = _FakeLocalTensor(torch.empty(0))
    untracked_empty = _FakeLocalTensor(torch.empty(0))
    ema_opt = types.SimpleNamespace(
        state={
            non_empty: {module._EMA_STATE_KEY: {}},
            empty: {module._EMA_STATE_KEY: {}},
            untracked_empty: {},
        }
    )

    ema._update_group(ema_opt, [non_empty, empty], [0.99])
    assert calls == [("group", ([non_empty], [0.99]))]
    calls.clear()
    ema._update_group(ema_opt, [empty], [0.99])
    assert calls == []
    ema._update_group(ema_opt, [non_empty, untracked_empty], [0.99])
    assert calls == [("group", ([non_empty, untracked_empty], [0.99]))]

    # Offloaded path: filter 0-numel pairs and short-circuit all-empty.
    calls.clear()
    offloaded_ema = fake_ema(offload_to_cpu=True)
    p_non_empty, e_non_empty = torch.ones(2), torch.zeros(2)
    p_empty, e_empty = torch.empty(0), torch.empty(0)
    offloaded_ema._update_offloaded([p_non_empty, p_empty], [e_non_empty, e_empty], 0.99)
    assert calls == [("offloaded", ([p_non_empty], [e_non_empty], 0.99))]
    calls.clear()
    offloaded_ema._update_offloaded([p_empty], [e_empty], 0.99)
    assert calls == []
