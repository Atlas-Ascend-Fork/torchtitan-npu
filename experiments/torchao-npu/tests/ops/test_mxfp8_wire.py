# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode
from torchao_npu.ops.mxfp8_wire import _contiguous_strides, _mxfp8_dequantize_or_empty, _mxfp8_quantize_or_empty
from torchao_npu.quantization.quant_configs import MXQuantizeConfig
from torchao_npu.quantized_tensors import MXTensor

pytestmark = pytest.mark.skipif(not torch_npu.npu.is_available(), reason="requires an Ascend NPU")


def test_quantize_empty_batch_skips_the_npu_kernel() -> None:
    """A rank holding no token still produces a well-formed wire pair.

    The empty branch is what keeps dynamic MoE token counts compile-safe, so the
    payload layout must stay ``(qdata, scale)`` rather than becoming ``None``.
    """
    activation = torch.empty((0, 128), device="npu", dtype=torch.bfloat16)

    qdata, scale = _mxfp8_quantize_or_empty(activation, 32, "rint", 1, 0.0)

    assert qdata.shape == (0, 128)
    assert qdata.dtype is torch.float8_e4m3fn
    assert scale.shape == (0, 2, 2)
    assert scale.dtype is torch.uint8


def test_dequantize_empty_batch_skips_the_npu_kernel() -> None:
    """An empty wire payload decodes to an empty tensor of the logical dtype."""
    quant_config = MXQuantizeConfig()
    qdata = torch.empty((0, 128), device="npu", dtype=torch.float8_e4m3fn)
    scale = torch.empty((0, 2, 2), device="npu", dtype=torch.uint8)
    wire = MXTensor(qdata, scale, torch.bfloat16, -1, quant_config)

    out = wire.dequantize()

    assert out.shape == (0, 128)
    assert out.dtype is torch.bfloat16
    assert out.device == qdata.device
    assert out.numel() == 0
    # That the dense kernel is skipped is proven by
    # ``test_empty_batch_never_calls_the_dense_kernel``; comparing two calls to the
    # same helper here would only restate the shape.


def test_dequantize_fake_strides_follow_the_qdata_layout() -> None:
    """The fake kernel advertises the layout the real dequantizer returns.

    ``MXTensor`` advertises contiguous logical strides, but a permuted wrapper keeps
    ``qdata`` in its permuted order and ``mx_dequantize`` hands the values back in that
    order. Deriving the fake strides from the wrapper alone would make compiled code
    assume a layout the kernel does not produce.
    """
    quant_config = MXQuantizeConfig()
    permuted = MXTensor.from_hp(torch.randn(4, 6, 8, device="npu", dtype=torch.bfloat16), quant_config, axis=-1)
    permuted = permuted.permute(1, 0, 2)

    eager = permuted.dequantize()
    mode = FakeTensorMode()
    with mode:
        fake = torch.ops.torchao_npu.mxfp8_dequantize_tensor.default(mode.from_tensor(permuted))

    assert tuple(eager.stride()) == tuple(fake.stride())
    # Sanity check that this case actually exercises the divergence: the wrapper's own
    # strides are contiguous, while the dequantized result follows ``qdata``.
    assert tuple(eager.stride()) != tuple(permuted.stride())


def test_dequantize_strides_match_eager_under_compile() -> None:
    """A compiled dequantize keeps the eager layout."""
    quant_config = MXQuantizeConfig()
    permuted = MXTensor.from_hp(torch.randn(4, 6, 8, device="npu", dtype=torch.bfloat16), quant_config, axis=-1)
    permuted = permuted.permute(1, 0, 2)

    eager = permuted.dequantize()
    compiled = torch.compile(lambda tensor: tensor.dequantize(), backend="inductor", fullgraph=True)
    out = compiled(permuted)

    assert tuple(out.stride()) == tuple(eager.stride())
    assert torch.equal(out, eager)


def test_quantize_scale_shape_follows_the_activation_rank() -> None:
    """Empty and fake scale metadata keep every leading dim, like the real kernel.

    ``npu_dynamic_mx_quant`` returns ``(*shape[:-1], packed_blocks, 2)``; dropping
    the middle dims would break ``MXTensor``'s ``scale.ndim == qdata.ndim + 1``
    contract for anything above 2D.
    """
    activation = torch.randn(2, 3, 64, device="npu", dtype=torch.bfloat16)
    empty = torch.empty(0, 3, 64, device="npu", dtype=torch.bfloat16)

    qdata, scale = _mxfp8_quantize_or_empty(activation, 32, "rint", 1, 0.0)
    empty_qdata, empty_scale = _mxfp8_quantize_or_empty(empty, 32, "rint", 1, 0.0)
    mode = FakeTensorMode()
    with mode:
        fake_qdata, fake_scale = _mxfp8_quantize_or_empty(mode.from_tensor(activation), 32, "rint", 1, 0.0)

    assert tuple(qdata.shape) == (2, 3, 64)
    assert tuple(scale.shape) == (2, 3, 1, 2)
    assert tuple(empty_qdata.shape) == (0, 3, 64)
    assert tuple(empty_scale.shape) == (0, 3, 1, 2)
    assert tuple(fake_qdata.shape) == tuple(qdata.shape)
    assert tuple(fake_scale.shape) == tuple(scale.shape)


def test_empty_batch_never_calls_the_dense_kernel(monkeypatch) -> None:
    """The empty branch short-circuits before the NPU quantizer/dequantizer.

    Comparing against the same helper cannot prove this, so both dense kernels are
    replaced with a hard failure and the empty payload must still go through.
    """
    import torchao_npu.ops.mxfp8_wire as wire_ops

    def _explode(*args, **kwargs):
        raise AssertionError("the dense kernel must not run for an empty payload")

    monkeypatch.setattr(wire_ops, "mx_quantize", _explode)
    monkeypatch.setattr(wire_ops, "mx_dequantize", _explode)

    qdata, scale = wire_ops._mxfp8_quantize_or_empty(
        torch.empty(0, 128, device="npu", dtype=torch.bfloat16), 32, "rint", 1, 0.0
    )
    assert tuple(qdata.shape) == (0, 128)
    assert tuple(scale.shape) == (0, 2, 2)

    out = wire_ops._mxfp8_dequantize_or_empty(qdata, scale, 32, torch.bfloat16)
    assert tuple(out.shape) == (0, 128)


def test_wire_roundtrip_compiles_with_dynamic_token_counts() -> None:
    """A compiled quantize/dequantize round trip survives both M > 0 and M == 0."""

    def roundtrip(activation: torch.Tensor) -> torch.Tensor:
        qdata, scale = _mxfp8_quantize_or_empty(activation, 32, "rint", 1, 0.0)
        return _mxfp8_dequantize_or_empty(qdata, scale, 32, torch.bfloat16)

    compiled = torch.compile(roundtrip, backend="inductor", dynamic=True, fullgraph=True)
    for rows in (4, 0, 9):
        activation = torch.randn(rows, 128, device="npu", dtype=torch.bfloat16)
        out = compiled(activation)
        assert tuple(out.shape) == (rows, 128)
        assert out.dtype is torch.bfloat16

    # The empty case must match the eager result, not just the shape.
    empty = torch.empty(0, 128, device="npu", dtype=torch.bfloat16)
    assert torch.equal(compiled(empty), roundtrip(empty))


@pytest.mark.parametrize("layout", ["permute", "transpose"])
def test_quantize_fake_strides_follow_the_quantizer_layout(layout: str) -> None:
    """The fake kernel reproduces the quantizer's layout for non-dense input.

    A permuted activation makes ``mx_quantize`` permute into descending-stride order
    and back, and a strided quant axis makes the operator copy into row-major
    outputs. Either way a contiguous fake would describe a different layout, and
    ``torch.compile`` rejects the kernel on the mismatch.
    """
    base = torch.randn(4, 6, 64, device="npu", dtype=torch.bfloat16)
    activation = base.permute(1, 0, 2) if layout == "permute" else base.transpose(1, 2)

    qdata, scale = _mxfp8_quantize_or_empty(activation, 32, "rint", 1, 0.0)
    mode = FakeTensorMode()
    with mode:
        fake_qdata, fake_scale = _mxfp8_quantize_or_empty(mode.from_tensor(activation), 32, "rint", 1, 0.0)

    assert tuple(fake_qdata.shape) == tuple(qdata.shape)
    assert tuple(fake_scale.shape) == tuple(scale.shape)
    assert tuple(fake_qdata.stride()) == tuple(qdata.stride())
    assert tuple(fake_scale.stride()) == tuple(scale.stride())

    compiled = torch.compile(
        lambda tensor: _mxfp8_quantize_or_empty(tensor, 32, "rint", 1, 0.0),
        backend="inductor",
        fullgraph=True,
    )
    compiled_qdata, compiled_scale = compiled(activation)

    assert torch.equal(compiled_qdata.view(torch.uint8), qdata.view(torch.uint8))
    assert torch.equal(compiled_scale, scale)
    assert tuple(compiled_scale.stride()) == tuple(scale.stride())


@pytest.mark.parametrize(
    "shape",
    [(4, 0, 64), (0, 4, 64), (4, 6, 0), (0, 0, 4), (4, 0), (0, 4), (3, 5, 7)],
)
def test_contiguous_strides_match_torch_empty(shape: tuple[int, ...]) -> None:
    """The layout helper reproduces ``torch.empty`` strides, empty dims included.

    ``torch.empty`` counts an empty dimension as one unit when it accumulates the
    stride, so ``(4, 0, 64)`` is still ``(64, 64, 1)``. Accumulating the raw size
    instead would collapse every outer stride to zero and make a compiled graph
    reject the empty payload on a stride mismatch.
    """
    assert _contiguous_strides(shape) == tuple(torch.empty(shape).stride())


def test_quantize_empty_branch_keeps_the_fake_layout(monkeypatch) -> None:
    """The empty branch allocates what the dense kernel would have returned.

    Fake and eager metadata must still agree on a zero-row payload, otherwise a
    compiled graph with an empty rank fails the stride check instead of the kernel.
    The payload is a genuine ``shape[0] == 0`` permuted activation, and both dense
    kernels are replaced with a hard failure so the branch cannot fall through to
    the real quantizer.
    """
    import torchao_npu.ops.mxfp8_wire as wire_ops

    def _explode(*args, **kwargs):
        raise AssertionError("the dense kernel must not run for an empty payload")

    monkeypatch.setattr(wire_ops, "mx_quantize", _explode)
    monkeypatch.setattr(wire_ops, "mx_dequantize", _explode)

    base = torch.empty(4, 6, 64, device="npu", dtype=torch.bfloat16)[:, :0, :]
    empty = base.permute(1, 0, 2)

    qdata, scale = wire_ops._mxfp8_quantize_or_empty(empty, 32, "rint", 1, 0.0)
    mode = FakeTensorMode()
    with mode:
        fake_qdata, fake_scale = wire_ops._mxfp8_quantize_or_empty(mode.from_tensor(empty), 32, "rint", 1, 0.0)

    assert tuple(empty.shape) == (0, 4, 64)
    assert tuple(qdata.shape) == tuple(fake_qdata.shape) == (0, 4, 64)
    assert tuple(scale.shape) == tuple(fake_scale.shape) == (0, 4, 1, 2)
    assert tuple(qdata.stride()) == tuple(fake_qdata.stride()) == (64, 64, 1)
    assert tuple(scale.stride()) == tuple(fake_scale.stride()) == (2, 2, 2, 1)

    compiled = torch.compile(
        lambda tensor: _mxfp8_quantize_or_empty(tensor, 32, "rint", 1, 0.0),
        backend="inductor",
        fullgraph=True,
    )
    compiled_qdata, compiled_scale = compiled(empty)

    assert tuple(compiled_qdata.shape) == (0, 4, 64)
    assert tuple(compiled_qdata.stride()) == tuple(qdata.stride())
    assert tuple(compiled_scale.stride()) == tuple(scale.stride())
