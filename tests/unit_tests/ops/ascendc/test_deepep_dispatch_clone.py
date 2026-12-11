# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression coverage for DeepEP dispatch receive-count ownership."""

import torch

import torchtitan_npu.ops.ascendc.deepep as deepep


def _require_init_fn(op):
    init_fn = getattr(op, "_init_fn", None)
    assert init_fn is not None, (
        "CustomOpDef._init_fn is required for this CPU regression test; "
        "update the test when the pinned torch version changes"
    )
    return init_fn


def test_deepep_dispatch_returns_handle_counts_copy():
    class _HandleValue:
        pass

    counts = torch.tensor([2, 2], dtype=torch.int64)
    handle_value = _HandleValue()
    handle_value.num_recv_tokens_per_expert = counts

    class _BufferValue:
        @staticmethod
        def dispatch(payload, **kwargs):
            del kwargs
            return payload, None, torch.tensor([0.2, 0.3, 0.4, 0.5]), handle_value

    dispatch_impl = _require_init_fn(deepep._dispatch_op_impl)
    buffer = deepep.ElasticBufferHandle(value=_BufferValue())
    x = torch.ones((2, 3))
    topk_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
    _, _, returned_counts, returned_handle = dispatch_impl(x, topk_idx, topk_weights, 2, 2, buffer)

    assert returned_handle.value is handle_value
    assert returned_counts.data_ptr() != counts.data_ptr()
    assert returned_counts.dtype == counts.dtype
    torch.testing.assert_close(returned_counts, counts)
    returned_counts.fill_(9)
    torch.testing.assert_close(counts, torch.tensor([2, 2]))


def test_deepep_dispatch_quantized_returns_handle_counts_copy():
    class _HandleValue:
        pass

    counts = torch.tensor([3, 3], dtype=torch.int64)
    handle_value = _HandleValue()
    handle_value.num_recv_tokens_per_expert = counts

    class _BufferValue:
        @staticmethod
        def dispatch(payload, **kwargs):
            del kwargs
            qdata, scale = payload
            return (qdata, scale), None, torch.tensor([0.2, 0.3, 0.4, 0.5]), handle_value

    dispatch_impl = _require_init_fn(deepep._dispatch_quantized_op_impl)
    buffer = deepep.ElasticBufferHandle(value=_BufferValue())
    qdata = torch.ones((2, 4), dtype=torch.uint8)
    scale = torch.ones((2, 1), dtype=torch.uint8)
    topk_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
    _, _, _, returned_counts, returned_handle = dispatch_impl(
        qdata, scale, topk_idx, topk_weights, 2, 2, buffer
    )

    assert returned_handle.value is handle_value
    assert returned_counts.data_ptr() != counts.data_ptr()
    assert returned_counts.dtype == counts.dtype
    torch.testing.assert_close(returned_counts, counts)
    returned_counts.fill_(9)
    torch.testing.assert_close(counts, torch.tensor([3, 3]))
