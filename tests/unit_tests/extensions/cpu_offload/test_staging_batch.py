# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for CpuStaging batched H2D/D2H pinning, cleanup, and bounce tracking."""

from __future__ import annotations

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from torchtitan_npu.extensions.cpu_offload import staging as staging_mod
from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging


class _FakeEvent:
    def __init__(self) -> None:
        self.sync_calls = 0

    def record(self, _stream=None) -> None:
        pass

    def synchronize(self) -> None:
        self.sync_calls += 1


class _FakeStream:
    def __init__(self, fail_sync: bool = False) -> None:
        self.fail_sync = fail_sync

    def wait_event(self, _event) -> None:
        pass

    def synchronize(self) -> None:
        if self.fail_sync:
            raise RuntimeError("sticky stream error")


class _CountingTensor:
    def __init__(self, device: str, *, pinned: bool) -> None:
        self.device, self.shape, self.dtype = torch.device(device), torch.Size((4,)), torch.float32
        self._pinned, self.pinned_checks = pinned, 0

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize

    def is_pinned(self) -> bool:
        self.pinned_checks += 1
        return self._pinned

    def record_stream(self, _stream) -> None:
        pass


def _patch_fake_npu(monkeypatch, *, copy_fn=None) -> tuple[CpuStaging, _FakeStream, dict[str, int]]:
    stream, counts = _FakeStream(), {"alloc": 0, "free": 0}
    monkeypatch.setattr(staging_mod.torch_npu.npu, "Event", _FakeEvent)
    monkeypatch.setattr(staging_mod.torch_npu.npu, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(staging_mod.torch_npu.npu, "current_stream", lambda _d: _FakeStream())
    monkeypatch.setattr(staging_mod.torch, "_foreach_copy_", copy_fn or (lambda _d, _s, non_blocking=False: None))

    def _alloc(nbytes: int, owner: str = "") -> torch.Tensor:
        counts["alloc"] += 1
        return torch.empty(nbytes, dtype=torch.uint8)

    def _free(_raw: torch.Tensor, owner: str = "") -> None:
        counts["free"] += 1

    monkeypatch.setattr(staging_mod.PinnedCpuStorage, "allocate", staticmethod(_alloc))
    monkeypatch.setattr(staging_mod.PinnedCpuStorage, "free", staticmethod(_free))
    staging = CpuStaging(torch.device("npu:0"), owner="test")
    staging._stream = stream
    return staging, stream, counts


def test_staging_batch_checks_is_pinned_once_and_honors_assume_pinned(monkeypatch) -> None:
    copied: list[object] = []
    staging, stream, _ = _patch_fake_npu(monkeypatch, copy_fn=lambda d, s, non_blocking=False: copied.append((d, s)))
    npu_dsts = [_CountingTensor("npu:0", pinned=False), _CountingTensor("npu:0", pinned=False)]
    for mode in ("h2d", "d2h"):
        for assume_pinned, expected in ((False, [1, 1]), (True, [0, 0])):
            cpu_ts = [_CountingTensor("cpu", pinned=True), _CountingTensor("cpu", pinned=True)]
            if mode == "h2d":
                staging.submit_h2d_batch(cpu_ts, npu_dsts, track=False, assume_pinned=assume_pinned)
            else:
                staging.submit_d2h_batch(
                    npu_dsts, cpu_ts, producer_stream=stream, track=False, assume_pinned=assume_pinned
                )
            assert [t.pinned_checks for t in cpu_ts] == expected
    assert len(copied) == 4


@pytest.mark.parametrize("mode", ["h2d", "d2h"])
def test_staging_batch_error_protects_sync_frees_bounces_and_preserves_cause(monkeypatch, mode: str) -> None:
    staging, stream, counts = _patch_fake_npu(
        monkeypatch, copy_fn=lambda _d, _s, non_blocking=False: (_ for _ in ()).throw(RuntimeError("copy boom"))
    )
    stream.fail_sync = True
    cpu_t, npu_t = torch.arange(4, dtype=torch.float32), _CountingTensor("npu:0", pinned=False)
    with pytest.raises(RuntimeError, match="copy boom"):
        if mode == "h2d":
            staging.submit_h2d_batch([cpu_t], [npu_t], stream=stream)
        else:
            staging.submit_d2h_batch([npu_t], [cpu_t], producer_stream=stream, stream=stream)
    assert counts == {"alloc": 1, "free": 1}


def test_submit_d2h_batch_executor_failure_frees_bounces(monkeypatch) -> None:
    staging, stream, counts = _patch_fake_npu(monkeypatch)
    events: list[_FakeEvent] = []
    monkeypatch.setattr(staging_mod.torch_npu.npu, "Event", lambda: events.append(_FakeEvent()) or events[-1])
    staging._executor = SimpleNamespace(submit=lambda _fn: (_ for _ in ()).throw(RuntimeError("executor down")))
    with pytest.raises(RuntimeError, match="executor down"):
        staging.submit_d2h_batch([_CountingTensor("npu:0", pinned=False)], [torch.zeros(4)], producer_stream=stream)
    assert events[-1].sync_calls == 1 and counts == {"alloc": 1, "free": 1}


def test_batch_bounce_handles_prune_completed_and_decouple_untracked_from_wait(monkeypatch) -> None:
    staging, stream, counts = _patch_fake_npu(monkeypatch)
    npu_t = _CountingTensor("npu:0", pinned=False)
    for _ in range(staging_mod._BOUNCE_SLOT_COUNT + 2):
        h = staging.submit_h2d_batch([torch.arange(4, dtype=torch.float32)], [npu_t], stream=stream, track=False)
        assert len(staging._batch_bounce_handles) == 1
        h.wait()
    assert counts["alloc"] == counts["free"] == staging_mod._BOUNCE_SLOT_COUNT + 2

    untracked = staging.submit_h2d_batch([torch.ones(4)], [npu_t], stream=stream, track=False)
    tracked = staging.submit_h2d_batch([torch.ones(4)], [npu_t], stream=stream, track=True)
    staging.wait()
    assert tracked._completed is True and untracked._completed is False and untracked.event.sync_calls == 0

    staging.close()
    assert untracked._completed is True and counts["alloc"] == counts["free"]
