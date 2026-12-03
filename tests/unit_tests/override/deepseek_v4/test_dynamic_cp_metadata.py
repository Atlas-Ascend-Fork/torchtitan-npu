# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch._dynamo.decorators import mark_unbacked
from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced
from torchtitan.models.deepseek_v4.compressor import compressed_cu_seqlens

from torchtitan_npu.models.deepseek_v4.metadata import build_v4_metadata
from torchtitan_npu.models.common.metadata import KernelFrame
from torchtitan_npu.override.deepseek_v4 import context_parallel as document_cp
from torchtitan_npu.override.deepseek_v4.cp_metadata import (
    DocumentCPLoadBalancer,
    DocumentCPPlan,
    dynamic_graph_metadata,
)


class _Frames(NamedTuple):
    q: KernelFrame
    swa_k: KernelFrame
    cmp_k: KernelFrame | None


def _replay_document_layouts(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    original_group = document_cp.cp_group
    document_cp.cp_group = lambda: dist.group.WORLD
    try:
        def joint(x, metadata):
            slab, _, bounds, _ = document_cp.compressor_input_layout(x, metadata)
            halo = document_cp.exchange(
                x.index_select(0, metadata.window.send_index),
                metadata.window.send_split,
                metadata.window.recv_split,
            )
            keys = torch.cat((x, halo)).index_select(0, metadata.window.key_indices[0])
            loss = slab.square().sum() + keys.square().sum()
            return slab, keys, torch.autograd.grad(loss, x)[0], bounds

        values = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
        # Hand-derived document chunks, causal window prefixes and global KV uses.
        cases = (
            ([4, 4], [[0, 1, 4, 5], [2, 3, 6, 7]],
             [[0, 1, 4, 5], list(range(8))], [2, 2, 1, 1, 2, 2, 1, 1], [[0, 4], [0, 4]]),
            ([2, 6], [[0, 2, 3, 4], [1, 5, 6, 7]],
             [[0, 2, 3, 4], [0, 1, 3, 4, 5, 6, 7]], [2, 1, 1, 2, 2, 1, 1, 1], [[0, 2, 4], [0, 4]]),
            ([8], [list(range(4)), list(range(4, 8))],
             [list(range(4)), list(range(2, 8))], [1, 1, 2, 2, 1, 1, 1, 1], [[0, 4], [0, 4]]),
        )
        replay = None
        for lengths, owned, window_ids, uses, expected_bounds in (*cases, cases[0]):
            offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
            positions = torch.cat([torch.arange(length) for length in lengths])
            row = build_v4_metadata(positions, 1, cu_seq_q=offsets, build_slots=False)
            balancer = DocumentCPLoadBalancer.Config().build(
                seq_len=8, cp_size=2, attention_metadata=SimpleNamespace(row=row)
            )
            permutation = balancer.generate_permutation()
            plan = DocumentCPPlan.build(permutation, offsets, cp_size=2, cp_rank=rank, head_tail=False)
            metadata = dynamic_graph_metadata(plan.prepare(
                row, window_size=3, overlap=False, build_entry=_Frames
            ))
            x = values[permutation.reshape(2, 4)[rank]].requires_grad_()
            torch.testing.assert_close(x, values[owned[rank]], rtol=0, atol=0)
            if replay is None:
                replay = run_traced(minimal_fx_tracer(joint)(x, metadata))
            slab, keys, grad, bounds = replay(x, metadata)

            torch.testing.assert_close(slab, values[rank * 4: (rank + 1) * 4], rtol=0, atol=0)
            torch.testing.assert_close(keys, values[window_ids[rank]], rtol=0, atol=0)
            counts = torch.tensor(uses, dtype=torch.float32)[owned[rank]]
            torch.testing.assert_close(grad, 2 * values[owned[rank]] * (1 + counts), rtol=0, atol=0)
            torch.testing.assert_close(bounds, torch.tensor(expected_bounds[rank], dtype=torch.int32), rtol=0, atol=0)
    finally:
        document_cp.cp_group = original_group
        dist.destroy_process_group()


def test_dynamic_document_layouts_replay_one_graph_with_exact_gloo_forward_backward(tmp_path, monkeypatch):
    # pytest's importlib mode creates the deepseek_v4 package in the parent;
    # spawned processes need its real parent directory to resolve this worker.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    mp.spawn(_replay_document_layouts, args=(f"file://{tmp_path / 'gloo-init'}",), nprocs=2, join=True)


def test_graph_compressor_zero_prefix_replays_changed_document_counts():
    def compress_bounds(bounds):
        with document_cp._GraphCompressorMetadataMode():
            return compressed_cu_seqlens(bounds, 4)

    replay = None
    for bounds, expected in (([0, 4, 12], [0, 1, 3]), ([0, 16], [0, 4]), ([0, 8, 16], [0, 2, 4])):
        bounds = torch.tensor(bounds, dtype=torch.int32)
        mark_unbacked(bounds, 0, min=2)
        if replay is None:
            replay = run_traced(minimal_fx_tracer(compress_bounds)(bounds))
        torch.testing.assert_close(replay(bounds), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)
