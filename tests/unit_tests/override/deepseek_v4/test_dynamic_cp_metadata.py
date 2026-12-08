# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch._dynamo.decorators import mark_unbacked
from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced
from torchtitan.models.deepseek_v4.compressor import compressed_cu_seqlens

from torchtitan_npu.models.common.metadata import KernelFrame
from torchtitan_npu.models.deepseek_v4.metadata import build_v4_metadata
from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
from torchtitan_npu.override.a3_workaround import A3KeyWorkaround
from torchtitan_npu.override.deepseek_v4 import context_parallel as document_cp
from torchtitan_npu.override.deepseek_v4.cp_metadata import (
    DocumentCPLoadBalancer,
    DocumentCPPlan,
    dynamic_graph_metadata,
)
from torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc import _SparseMLA
from torchtitan_npu.override.deepseek_v4_1.sparse_attn import asc
from torchtitan_npu.override.deepseek_v4_1.sparse_attn import ascendc as v41_sparse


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
            (
                [4, 4],
                [[0, 1, 4, 5], [2, 3, 6, 7]],
                [[0, 1, 4, 5], list(range(8))],
                [2, 2, 1, 1, 2, 2, 1, 1],
                [[0, 4], [0, 4]],
            ),
            (
                [2, 6],
                [[0, 2, 3, 4], [1, 5, 6, 7]],
                [[0, 2, 3, 4], [0, 1, 3, 4, 5, 6, 7]],
                [2, 1, 1, 2, 2, 1, 1, 1],
                [[0, 2, 4], [0, 4]],
            ),
            (
                [8],
                [list(range(4)), list(range(4, 8))],
                [list(range(4)), list(range(2, 8))],
                [1, 1, 2, 2, 1, 1, 1, 1],
                [[0, 4], [0, 4]],
            ),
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
            metadata = dynamic_graph_metadata(plan.prepare(row, window_size=3, overlap=False, build_entry=_Frames))
            x = values[permutation.reshape(2, 4)[rank]].requires_grad_()
            torch.testing.assert_close(x, values[owned[rank]], rtol=0, atol=0)
            if replay is None:
                replay = run_traced(minimal_fx_tracer(joint)(x, metadata))
            slab, keys, grad, bounds = replay(x, metadata)

            shard_start, shard_end = rank * 4, (rank + 1) * 4
            torch.testing.assert_close(slab, values[shard_start:shard_end], rtol=0, atol=0)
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


def test_v41_row_boundaries_replay_changed_document_counts():
    def row_layout(metadata):
        entry = metadata.entries[0]
        return (
            entry.cu_seq_q.diff(),
            entry.cu_seq_k.diff(),
            torch.arange(entry.cu_seq_q.size(0)),
            torch.arange(entry.cu_seq_k.size(0)),
        )

    kernel = CompressedSparseInnerAttention2.Config(window_size=3, softmax_scale=0.5, compress_ratio=2)
    replay = None
    for lengths, pooled, indices in (
        ([8, 8], [4, 4], [0, 1, 2]),
        ([16], [8], [0, 1]),
        ([4, 12], [2, 6], [0, 1, 2]),
    ):
        positions = torch.cat([torch.arange(length) for length in lengths])
        row = kernel.build_attention_metadata(positions)
        balancer = DocumentCPLoadBalancer.Config().build(
            seq_len=16, cp_size=2, attention_metadata=SimpleNamespace(row=row)
        )
        plan = DocumentCPPlan.build(
            balancer.generate_permutation(), row.cu_seq_q, cp_size=2, cp_rank=0, head_tail=False
        )
        metadata = dynamic_graph_metadata(
            plan.prepare(
                row, window_size=3, overlap=False, build_entry=lambda row=row, **frames: replace(row, **frames)
            )
        )
        if replay is None:
            replay = run_traced(minimal_fx_tracer(row_layout)(metadata))
        actual = replay(metadata)

        for result, expected in zip(actual, (lengths, pooled, indices, indices), strict=True):
            torch.testing.assert_close(result, torch.tensor(expected, dtype=result.dtype), rtol=0, atol=0)


@pytest.fixture
def cpu_v41_metadata_kernels(monkeypatch):
    # Isolate opaque CANN records/attention; retain the real frame builders and gathers.
    monkeypatch.setattr(v41_sparse, "_IS_A5", False)
    for name, size in (
        ("sparse_flash_mla_metadata", 1024),
        ("sparse_flash_mla_grad_metadata", 1024),
        ("lightning_indexer_metadata", 2048),
        ("sparse_lightning_indexer_kl_loss_grad_metadata", 64),
    ):
        monkeypatch.setattr(
            torch.ops.cann_ops_transformer,
            name,
            lambda *args, size=size, **kwargs: torch.arange(size, dtype=torch.int32),
        )

    def attention(query, window, pool, indices, sink, metadata, options, *args):
        return query * (options["cu_seqlens_q"].numel() - 1) + window.sum() + sink.sum(), None

    monkeypatch.setattr(_SparseMLA, "apply", attention)


def _v41_cp_metadata(lengths, *, ratio=0, query_used=None, window_used=None, pool_used=None):
    kernel = asc(
        CompressedSparseInnerAttention2.Config(window_size=3, softmax_scale=0.5, compress_ratio=ratio),
        num_heads=1,
        head_dim=2,
        index_num_heads=1,
        index_head_dim=2,
        index_topk=2,
        a3_csa_reference=True,
    )
    positions = torch.cat([torch.arange(length) for length in lengths])
    packed = document_cp.CPAttention.Config(kernel=kernel).build_attention_metadata(positions)
    attach_records = packed.attach_records

    def partial_frames(row):
        # Exercise valid per-document prefixes, including empty compact queries.
        frames = {}
        for name, used in (("q", query_used), ("swa_k", window_used), ("cmp_k", pool_used)):
            if used is not None:
                frames[name] = replace(getattr(row, name), seqused=torch.tensor(used, dtype=torch.int32))
        return attach_records(replace(row, **frames))

    layout = DocumentCPLoadBalancer.Config().build(seq_len=positions.numel(), attention_metadata=packed, cp_size=2)
    permutation = layout.generate_permutation()
    plan = DocumentCPPlan.build(permutation, packed.row.q.cu_seqlens, cp_size=2, cp_rank=0, head_tail=False)
    metadata = document_cp.CPAttention.prepare_cp_metadata(
        replace(packed, attach_records=partial_frames), permutation=permutation, plan=plan
    )
    return kernel.build().eval(), dynamic_graph_metadata(metadata)


def _window_joint(attention):
    def joint(query, keys, sink, metadata):
        output = attention(query, keys, sink, metadata.entries[0])
        return output, torch.autograd.grad(output.square().sum(), (query, keys, sink))

    return joint


def test_v41_compact_frame_replays_two_one_two_documents_with_exact_gradients(cpu_v41_metadata_kernels):
    query = torch.arange(1, 17, dtype=torch.float64).reshape(8, 1, 2).requires_grad_()
    keys = torch.arange(1, 17, dtype=torch.float64).reshape(8, 2).requires_grad_()
    sink = torch.tensor([2.0], requires_grad=True)
    replay = None
    for lengths, documents in (([8, 8], 2), ([16], 1), ([4, 12], 2)):
        attention, metadata = _v41_cp_metadata(lengths)
        entry = metadata.entries[0]
        assert isinstance(entry, v41_sparse.AscV41Metadata)
        assert entry.aicpu_metadata.sparse_attn.window_query is not entry.q
        if replay is None:
            replay = run_traced(minimal_fx_tracer(_window_joint(attention))(query, keys, sink, metadata))

        output, gradients = replay(query, keys, sink, metadata)
        expected = query.detach() * documents + 138
        expected_gradients = (
            2 * documents * expected,
            torch.full_like(keys, 2 * expected.sum()),
            (2 * expected.sum()).to(sink).reshape_as(sink),
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for actual, expected_gradient in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, expected_gradient, rtol=0, atol=0)
        for record in (entry.aicpu_metadata.sparse_attn.fwd, entry.aicpu_metadata.sparse_attn.bwd):
            assert not getattr(record, "_dynamo_unbacked_indices", ())


def test_v41_positive_query_and_window_gathers_replay_with_exact_gradients(cpu_v41_metadata_kernels):
    query = torch.arange(1, 17, dtype=torch.float64).reshape(8, 1, 2).requires_grad_()
    keys = torch.arange(1, 17, dtype=torch.float64).reshape(8, 2).requires_grad_()
    sink = torch.tensor([2.0], requires_grad=True)
    replay = None
    for query_used, window_used, query_rows, key_rows in (
        ([1, 2], [2, 3], [0, 4, 5], [0, 1, 4, 5, 6]),
        ([3, 3], [3, 3], [0, 1, 2, 4, 5, 6], [0, 1, 2, 4, 5, 6]),
    ):
        attention, metadata = _v41_cp_metadata([8, 8], query_used=query_used, window_used=window_used)
        if replay is None:
            replay = run_traced(minimal_fx_tracer(_window_joint(attention))(query, keys, sink, metadata))

        output, gradients = replay(query, keys, sink, metadata)
        expected = torch.zeros_like(query)
        expected[query_rows] = query.detach()[query_rows] * 2 + keys.detach()[key_rows].sum() + 2
        query_gradient, key_gradient = torch.zeros_like(query), torch.zeros_like(keys)
        query_gradient[query_rows] = 4 * expected[query_rows]
        key_gradient[key_rows] = 2 * expected.sum()
        expected_gradients = (query_gradient, key_gradient, (2 * expected.sum()).to(sink).reshape_as(sink))
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for actual, expected_gradient in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("used", [None, [0, 0]], ids=["identity", "empty"])
def test_v41_compact_query_identity_or_empty_branch_traces_without_unbacked_condition(used, cpu_v41_metadata_kernels):
    attention, metadata = _v41_cp_metadata([8, 8], query_used=used)
    query = torch.ones(8, 1, 2, requires_grad=True)
    keys = torch.ones(8, 2, requires_grad=True)
    sink = torch.ones(1, requires_grad=True)

    traced = minimal_fx_tracer(_window_joint(attention))(query, keys, sink, metadata)
    output, gradients = run_traced(traced)(query, keys, sink, metadata)

    expected = torch.full_like(query, 19 if used is None else 0)
    expected_gradients = (
        torch.full_like(query, 76 if used is None else 0),
        torch.full_like(keys, 608 if used is None else 0),
        torch.full_like(sink, 608 if used is None else 0),
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    for actual, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected_gradient, rtol=0, atol=0)


def test_v41_positive_pool_gather_replays_exact_rows_and_gradients_with_static_records(cpu_v41_metadata_kernels):
    def joint(keys, metadata):
        output = A3KeyWorkaround.indexer_keys(keys, metadata.entries[0], a5=False)
        return output, torch.autograd.grad(output.square().sum(), keys)[0]

    keys = torch.arange(1, 17, dtype=torch.float64).reshape(8, 2).requires_grad_()
    replay = None
    for used, selected in (([1, 1], [0, 4]), ([1, 2], [0, 4, 5]), ([2, 2], [0, 1, 4, 5])):
        _, metadata = _v41_cp_metadata([8, 8], ratio=2, pool_used=used)
        if replay is None:
            replay = run_traced(minimal_fx_tracer(joint)(keys, metadata))

        output, gradient = replay(keys, metadata)
        expected_gradient = torch.zeros_like(keys)
        expected_gradient[selected] = 2 * keys.detach()[selected]
        torch.testing.assert_close(output, keys.detach()[selected], rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
        records = metadata.entries[0].aicpu_metadata.lightning_indexer
        assert records.fwd.shape == (2048,) and records.bwd.shape == (64,)
        assert not getattr(records.fwd, "_dynamo_unbacked_indices", ())
        assert not getattr(records.bwd, "_dynamo_unbacked_indices", ())
