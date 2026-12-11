# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch_npu

import torchtitan_npu.extensions.cpu_offload.cpu_offload_adamw as adamw_module
from torchtitan_npu.extensions.cpu_offload.cpu_offload_adamw import CpuOffloadAdamW, _AdamWEntry
from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging

requires_npu = pytest.mark.skipif(not torch_npu.npu.is_available(), reason="NPU not available")


class _RecordingStaging:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.stream = object()
        self.h2d_batches: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], object]] = []
        self.d2h_batches: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], object, object]] = []
        self.events: list[tuple[str, object]] = []
        self.wait_calls = 0

    def _copy(self, kind: str, idx: int, sources, destinations):
        self.events.append((kind, idx))
        with torch.no_grad():
            for src, dst in zip(sources, destinations, strict=True):
                dst.copy_(src)
        return SimpleNamespace(wait_on=lambda s, i=idx, k=kind: self.events.append((f"wait_{k}", (i, s))))

    def submit_h2d_batch(self, sources, destinations, *, stream):
        s, d = tuple(sources), tuple(destinations)
        self.h2d_batches.append((s, d, stream))
        return self._copy("h2d", len(self.h2d_batches) - 1, s, d)

    def submit_d2h_batch(self, sources, destinations, *, producer_stream, stream):
        s, d = tuple(sources), tuple(destinations)
        self.d2h_batches.append((s, d, producer_stream, stream))
        return self._copy("d2h", len(self.d2h_batches) - 1, s, d)

    def wait(self) -> None:
        self.wait_calls += 1


def _optimizer(staging: _RecordingStaging) -> CpuOffloadAdamW:
    return CpuOffloadAdamW([torch.nn.Parameter(torch.empty(0))], staging=staging, offload_states=True)


def _entry(index: int, *, dtype: torch.dtype = torch.float32) -> _AdamWEntry:
    p = torch.arange(4, dtype=dtype) + index
    g, m, v = (torch.full_like(p, base + index) for base in (10, 20, 30))
    return _AdamWEntry(p, {}, {"exp_avg": m, "exp_avg_sq": v}, (p, g, m, v))


def test_enqueue_batch_copies_all_active_states_in_one_batch() -> None:
    staging = _RecordingStaging()
    optimizer = _optimizer(staging)
    entries = (_entry(0), _entry(1))
    batch = optimizer._enqueue_batch(0, entries, compute_stream=object())
    assert len(staging.h2d_batches) == 1
    sources, destinations, stream = staging.h2d_batches[0]
    assert stream is staging.stream
    expected_sources = tuple(t for e in entries for t in (e.canonical[1], e.canonical[0], *e.canonical[2:]))
    assert len(sources) == len(expected_sources)
    assert all(s is exp for s, exp in zip(sources, expected_sources, strict=True))
    assert len({t.data_ptr() for t in destinations}) == len(destinations)
    for src, dst in zip(sources, destinations, strict=True):
        torch.testing.assert_close(dst, src)
    assert batch.entries == entries and len(batch.works) == len(entries)
    for e, w in zip(entries, batch.works, strict=True):
        for got, exp in zip((w.parameter, w.gradient, w.exp_avg, w.exp_avg_sq), e.canonical, strict=True):
            torch.testing.assert_close(got, exp)


def test_enqueue_batch_splits_copy_groups_at_dtype_boundary() -> None:
    staging = _RecordingStaging()
    optimizer = _optimizer(staging)
    entries = (_entry(0), _entry(1, dtype=torch.float64), _entry(2))
    optimizer._enqueue_batch(0, entries, compute_stream=object())
    assert len(staging.h2d_batches) == 2
    expected_groups = (
        tuple(t for e in (entries[0], entries[2]) for t in (e.canonical[1], e.canonical[0], *e.canonical[2:])),
        (entries[1].canonical[1], entries[1].canonical[0], *entries[1].canonical[2:]),
    )
    for (sources, destinations, stream), expected in zip(staging.h2d_batches, expected_groups, strict=True):
        assert stream is staging.stream and len({s.dtype for s in sources}) == 1
        assert all(s is exp for s, exp in zip(sources, expected, strict=True))
        for src, dst in zip(sources, destinations, strict=True):
            assert src.dtype == dst.dtype
            torch.testing.assert_close(dst, src)


def test_entry_batches_respect_work_buffer_limit(monkeypatch) -> None:
    optimizer = _optimizer(_RecordingStaging())
    monkeypatch.setattr(adamw_module, "_BATCH_BYTES", 100)
    entries = (_entry(0), _entry(1), _entry(2))
    batches = tuple(optimizer._iter_entry_batches(entries))
    assert tuple(len(b) for b in batches) == (1, 1, 1)
    assert tuple(b[0] for b in batches) == entries


def test_enqueue_batch_reuses_cached_gradient_without_work_buffer() -> None:
    staging = _RecordingStaging()
    optimizer = _optimizer(staging)
    entry = _entry(0)
    optimizer._clip_channel = SimpleNamespace(take_gradient=lambda _p, _g: entry.canonical[1])
    batch = optimizer._enqueue_batch(0, (entry,), compute_stream=object())
    assert all(key[1] != 1 for key in batch.buffer_keys)
    assert all(key[1] != 1 for key in optimizer._work_buffers)
    assert len(staging.h2d_batches[0][0]) == 3


def test_step_ping_pong_prefetches_next_bucket_and_reuses_two_slabs(monkeypatch) -> None:
    staging = _RecordingStaging()
    compute_stream, d2h_stream = object(), object()
    monkeypatch.setattr(adamw_module.torch_npu.npu, "current_stream", lambda _d: compute_stream)
    monkeypatch.setattr(adamw_module.torch_npu.npu, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(adamw_module, "_BATCH_BYTES", 80)  # 64B/entry -> 1 param per bucket

    params = [torch.nn.Parameter(torch.arange(4, dtype=torch.float32) + i) for i in range(4)]
    for i, p in enumerate(params):
        p.grad = torch.full_like(p, 0.5 + i)

    optimizer = CpuOffloadAdamW(params, lr=1e-2, staging=staging, offload_states=True)
    optimizer._d2h_stream = d2h_stream
    orig_update = optimizer._update_one
    param_index = {id(p): i for i, p in enumerate(params)}

    def recording_update(entry, work) -> None:
        staging.events.append(("compute", param_index[id(entry.parameter)]))
        orig_update(entry, work)

    monkeypatch.setattr(optimizer, "_update_one", recording_update)
    optimizer.step()

    expected = [("h2d", 0), ("h2d", 1)]
    for i in range(4):
        expected += [("wait_h2d", (i, compute_stream)), ("compute", i), ("d2h", i)]
        if i + 2 < 4:
            expected += [("wait_d2h", (i, staging.stream)), ("h2d", i + 2)]
    assert staging.events == expected
    assert all(stream is d2h_stream for _, _, _, stream in staging.d2h_batches)
    ptrs = [tuple(dst.data_ptr() for dst in dsts) for _srcs, dsts, _s in staging.h2d_batches]
    assert ptrs[0] == ptrs[2] and ptrs[1] == ptrs[3] and set(ptrs[0]).isdisjoint(set(ptrs[1]))
    assert {key[0] for key in optimizer._work_buffers} == {0, 1}
    assert staging.wait_calls == 1


@requires_npu
@pytest.mark.parametrize("offload_states", [True, False])
@pytest.mark.parametrize("fused", [False, True])
def test_step_ping_pong_matches_reference_and_bounds_slabs_on_npu(
    monkeypatch, offload_states: bool, fused: bool
) -> None:
    torch.manual_seed(42)
    device = torch.device("npu", torch_npu.npu.current_device())
    monkeypatch.setattr(adamw_module, "_BATCH_BYTES", 64 * 1024)  # 64 KiB -> 6 buckets

    init_weights = [torch.randn(64, 64, dtype=torch.float32) for _ in range(6)]
    offload_params = [torch.nn.Parameter(w.clone().pin_memory()) for w in init_weights]
    ref_params = [torch.nn.Parameter(w.clone().to(device)) for w in init_weights]
    staging = CpuStaging(device, owner=f"test-adamw-pp-{offload_states}-{fused}")
    try:
        kw = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05, fused=fused)
        opt_offload = CpuOffloadAdamW(offload_params, **kw, staging=staging, offload_states=offload_states)
        opt_ref = torch.optim.AdamW(ref_params, **kw, foreach=False)
        for step in range(3):
            torch.manual_seed(100 + step)
            for p_off, p_ref in zip(offload_params, ref_params, strict=True):
                g = torch.randn_like(p_off)
                p_off.grad = g.clone().pin_memory()
                p_ref.grad = g.to(device)
            opt_offload.step()
            opt_ref.step()
            torch_npu.npu.synchronize()

        for p_off, p_ref in zip(offload_params, ref_params, strict=True):
            torch.testing.assert_close(p_off, p_ref.cpu(), rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    opt_offload.state[p_off][key].cpu(), opt_ref.state[p_ref][key].cpu(), rtol=0, atol=0
                )

        assert {key[0] for key in opt_offload._work_buffers} == {0, 1}
        total_slab_bytes = sum(t.numel() * t.element_size() for t in opt_offload._work_buffers.values())
        assert total_slab_bytes <= 2 * adamw_module._BATCH_BYTES
    finally:
        staging.close()
