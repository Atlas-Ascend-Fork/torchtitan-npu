# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import deque

import pytest
import torch
from torchao_npu.ops import mxfp8_all_to_all as exchange_ops
from torchao_npu.quantization.quant_configs import MXQuantizeConfig
from torchao_npu.quantization.quant_primitives.mx import mx_quantize
from torchao_npu.quantized_tensors.mx_tensor import MXTensor

_QUANT_PARAMS = (32, "rint", 1, 0.0)
_EXCHANGES = (exchange_ops.mxfp8_all_to_all, exchange_ops.mxfp8_all_to_all_quantized)


@pytest.mark.parametrize("exchange", _EXCHANGES)
@pytest.mark.parametrize(
    "shape, block_size, error",
    [
        ((64,), 32, "expects a 2D"),
        ((1, 2, 64), 32, "expects a 2D"),
        ((2, 64), 0, "block_size"),
        ((2, 64), 48, "block_size"),
    ],
)
def test_mxfp8_all_to_all_rejects_invalid_activation(exchange, shape, block_size, error):
    with pytest.raises(ValueError, match=error):
        exchange(torch.empty(shape), [2], [2], quant_params=(block_size, *_QUANT_PARAMS[1:]))


def _wire_bytes(tensor):
    if tensor.shape[0] == 0:
        return tensor.new_empty((0, 64), dtype=torch.uint8), tensor.new_empty((0, 1, 2), dtype=torch.uint8)
    config = MXQuantizeConfig(block_size=32, round_mode="rint", scale_alg=1, dst_type_max=0.0)
    qdata, scale = mx_quantize(tensor, axis=-1, config=config)
    return qdata.view(torch.uint8), scale.view(torch.uint8)


def _rows(count, offset):
    return torch.arange(offset, offset + count * 64, device="npu", dtype=torch.bfloat16).reshape(count, 64)


def _assert_exchange_output(actual, expected, *, quantized):
    if quantized:
        assert isinstance(actual, MXTensor)
        qdata, scale = _wire_bytes(expected)
        torch.testing.assert_close(actual.qdata.view(torch.uint8), qdata, rtol=0, atol=0)
        torch.testing.assert_close(actual.scale.view(torch.uint8), scale, rtol=0, atol=0)
    else:
        assert not isinstance(actual, MXTensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("exchange", _EXCHANGES)
@pytest.mark.parametrize(
    "input_splits, output_splits",
    [([1, 2], [1, 3]), ([0, 0], [0, 3])],
    ids=["uneven", "empty-sender"],
)
def test_mxfp8_all_to_all_transports_wire_payload_and_reverses_splits(
    monkeypatch, exchange, input_splits, output_splits
):
    # Exercise the real NPU quantizer and autograd functions with a scripted peer.
    # The two-rank HCCL transport itself is exercised by the integration test.
    dispatch = exchange is exchange_ops.mxfp8_all_to_all_quantized
    num_input, num_output = sum(input_splits), sum(output_splits)
    activation = _rows(num_input, 1).requires_grad_()
    received = _rows(num_output, 32)
    out_grad = _rows(num_output, 13)
    received_grad = _rows(num_input, 20)
    group = torch.distributed.ProcessGroup(0, 2)

    calls = deque()
    if dispatch:
        calls.extend(zip(_wire_bytes(activation.detach()), _wire_bytes(received), strict=True))
    else:
        calls.append((activation.detach(), received))

    def all_to_all_single(tensor, *, output_split_sizes, input_split_sizes, group):
        assert group is expected_group
        assert input_split_sizes == send_splits
        assert output_split_sizes == recv_splits
        expected_input, peer_output = calls.popleft()
        torch.testing.assert_close(tensor, expected_input, rtol=0, atol=0)
        return peer_output.clone()

    expected_group = group
    send_splits, recv_splits = input_splits, output_splits
    monkeypatch.setattr(exchange_ops, "all_to_all_single", all_to_all_single)
    output = exchange(activation, output_splits, input_splits, group, quant_params=_QUANT_PARAMS)
    assert not calls
    _assert_exchange_output(output, received, quantized=dispatch)

    send_splits, recv_splits = output_splits, input_splits
    if dispatch:
        calls.append((out_grad, received_grad))
    else:
        calls.extend(zip(_wire_bytes(out_grad), _wire_bytes(received_grad), strict=True))
    (input_grad,) = torch.autograd.grad(output, activation, out_grad)
    assert not calls
    _assert_exchange_output(input_grad, received_grad, quantized=not dispatch)
