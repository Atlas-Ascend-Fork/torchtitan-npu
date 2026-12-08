# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verify the Standard dispatcher preserves MXFP8 row layout and gradients."""

import pytest
import torch

pytest.importorskip("torchao")
pytest.importorskip("torchao_npu")

from torchao_npu.quantization.quant_configs import MXQuantizeConfig
from torchao_npu.quantized_tensors.mx_tensor import MXTensor

from torchtitan_npu.extensions.adaptor.torchao.standard_token_dispatcher import _MXFP8ReRouting, _RestoreRankOrder


def _wire_rows(row_bytes, scale_bytes, *, requires_grad=False):
    qdata = torch.tensor(row_bytes, dtype=torch.uint8).reshape(-1, 1).repeat(1, 64).view(torch.float8_e4m3fn)
    scale = torch.tensor(scale_bytes, dtype=torch.uint8).reshape(-1, 1, 2)
    return MXTensor(qdata, scale, torch.bfloat16, -1, MXQuantizeConfig(), requires_grad=requires_grad)


def _assert_wire_rows(tensor, row_bytes, scale_bytes):
    assert isinstance(tensor, MXTensor)
    expected = _wire_rows(row_bytes, scale_bytes)
    torch.testing.assert_close(tensor.qdata.view(torch.uint8), expected.qdata.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(tensor.scale, expected.scale, rtol=0, atol=0)


def test_standard_dispatch_keeps_wire_rows_and_scores_aligned_through_reroute():
    # Rank 0 contributes two rows to expert 1; rank 1 contributes one to expert 0.
    counts = torch.tensor([[0, 2], [1, 0]])
    activation = _wire_rows([64, 65, 66], [[125, 126], [127, 128], [129, 130]], requires_grad=True)
    scores = torch.tensor([0.25, 0.5, 0.75], requires_grad=True)

    def fused_reroute_reference(data, counts_per_rank, router_scores):
        torch.testing.assert_close(counts_per_rank, counts)
        return (
            torch.cat((data[2:], data[:2])),
            torch.cat((router_scores[2:], router_scores[:2])),
            torch.tensor([1, 2, 0], dtype=torch.int32),
            torch.tensor([1, 2]),
        )

    routed, routed_scores, restore, expert_counts = _MXFP8ReRouting.apply(
        activation, counts, scores, fused_reroute_reference
    )
    _assert_wire_rows(routed, [66, 64, 65], [[129, 130], [125, 126], [127, 128]])
    torch.testing.assert_close(routed_scores, torch.tensor([0.75, 0.25, 0.5]))
    torch.testing.assert_close(restore, torch.tensor([1, 2, 0], dtype=torch.int32))
    torch.testing.assert_close(expert_counts, torch.tensor([1, 2]))

    grad_rows = torch.tensor([4, 8, 16], dtype=torch.bfloat16).reshape(3, 1).expand(3, 64)
    grad_activation, grad_scores = torch.autograd.grad(
        (routed, routed_scores), (activation, scores), (grad_rows, torch.tensor([2.0, 3.0, 5.0]))
    )
    expected_rows = torch.tensor([8, 16, 4], dtype=torch.bfloat16).reshape(3, 1).expand(3, 64)
    torch.testing.assert_close(grad_activation, expected_rows)
    torch.testing.assert_close(grad_scores, torch.tensor([3.0, 5.0, 2.0]))


def test_standard_combine_restores_rank_order_and_returns_expert_major_wire_gradient():
    expert_major = torch.tensor([30, 10, 20], dtype=torch.bfloat16).reshape(3, 1).repeat(1, 64)
    expert_major.requires_grad_()
    restore = torch.tensor([1, 2, 0], dtype=torch.int32)

    rank_major = _RestoreRankOrder.apply(expert_major, restore)
    expected = torch.tensor([10, 20, 30], dtype=torch.bfloat16).reshape(3, 1).expand(3, 64)
    torch.testing.assert_close(rank_major, expected, rtol=0, atol=0)

    grad = _wire_rows([50, 51, 52], [[121, 122], [123, 124], [125, 126]])
    (expert_grad,) = torch.autograd.grad(rank_major, expert_major, grad)
    _assert_wire_rows(expert_grad, [52, 50, 51], [[125, 126], [121, 122], [123, 124]])


@pytest.mark.parametrize(
    "quant_axis, elem_dtype, num_rows",
    [(0, torch.float8_e4m3fn, 64), (-1, torch.float8_e5m2, 0)],
    ids=["wrong-quant-axis", "wrong-dtype-empty-rank"],
)
def test_standard_reroute_rejects_incompatible_wire_layout(quant_axis, elem_dtype, num_rows):
    scale_shape = (1, 64, 2) if quant_axis == 0 else (num_rows, 1, 2)
    activation = MXTensor(
        torch.empty((num_rows, 64), dtype=elem_dtype),
        torch.empty(scale_shape, dtype=torch.uint8),
        torch.bfloat16,
        quant_axis,
        MXQuantizeConfig(elem_dtype=elem_dtype),
    )

    with pytest.raises(ValueError, match="requires a last-axis float8_e4m3fn MXTensor"):
        _MXFP8ReRouting.apply(activation, torch.tensor([[num_rows]]), None, None)
