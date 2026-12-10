# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the ``mhc_pre_sinkhorn`` autograd registration to torch's call conventions.

torch's ``make_autograd_impl`` calls ``setup_context`` with keyword arguments and
adds ``keyword_only_inputs`` once the schema declares any keyword-only argument.
ops-transformer added ``*, bool enable_hf32=True`` next to the optional
``pre_mix`` to ``mhc_pre_sinkhorn``, so the registration has to serve both
conventions while deployments still run the legacy nine-argument schema.

The kernels are CPU stand-ins: they only prove how the registration hands
operands to the backward formulas; the ACLNN kernels are covered on hardware.
"""

import pytest
import torch

from torchtitan_npu.ops.ascendc import mhc as mhc_ops

# Deployed schema (CANN 9.2.0 and earlier): no keyword-only argument, so torch
# calls ``setup_context(ctx, inputs, output)``.
LEGACY_SCHEMA = (
    "mhc_pre_sinkhorn(Tensor x, Tensor phi, Tensor alpha, Tensor bias, "
    "int hcMult, int numIters, float hcEps, float normEps, bool outFlag) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)

# ops-transformer ``mhc/mhc_pre_sinkhorn`` (2026-11): ``pre_mix`` stays
# positional because ``register_autograd`` rejects keyword-only tensors, while
# ``enable_hf32`` is keyword-only, which also makes torch pass
# ``keyword_only_inputs`` to the callback.
KEYWORD_ONLY_SCHEMA = (
    "mhc_pre_sinkhorn(Tensor x, Tensor phi, Tensor alpha, Tensor bias, "
    "int hcMult, int numIters, float hcEps, float normEps, bool outFlag, "
    "Tensor? pre_mix=None, *, bool enable_hf32=True) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)

# V4.1 form: the caller always passes ``pre_mix``.
PREMIX_SCHEMA = (
    "mhc_pre_sinkhorn(Tensor x, Tensor phi, Tensor alpha, Tensor bias, "
    "int hcMult, int numIters, float hcEps, float normEps, bool outFlag, "
    "Tensor? pre_mix=None) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)

# Dropping a ``torch.library.Library`` handle deregisters its ops.
_LIBRARIES = []

# Values the stand-in forward stamps on ``h_pre`` .. ``norm_out`` so the
# backward can prove which operand slot each saved tensor came from.
_SAVED_OUTPUT_VALUES = (3.0, 4.0, 5.0, 6.0, 7.0)


@pytest.fixture
def backward_calls(monkeypatch):
    """Record ``mhc_pre_sinkhorn_backward`` calls on the CANN op namespace."""
    calls = []

    def mhc_pre_sinkhorn_backward(*args):
        calls.append(args)
        x, phi, alpha, bias = args[3:7]
        return (
            torch.zeros_like(x),
            torch.ones_like(phi),
            torch.full_like(alpha, 2.0),
            torch.full_like(bias, 3.0),
        )

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "mhc_pre_sinkhorn_backward", mhc_pre_sinkhorn_backward, raising=False
    )
    return calls


@pytest.fixture
def premix_backward_calls(monkeypatch):
    """Record ``mhc_pre_sinkhorn_backward_v2`` calls and return a gradPremix."""
    calls = []

    def mhc_pre_sinkhorn_backward_v2(*args, **kwargs):
        calls.append((args, kwargs))
        x, phi, alpha, bias = args[3:7]
        return (
            torch.zeros_like(x),
            torch.ones_like(phi),
            torch.full_like(alpha, 2.0),
            torch.full_like(bias, 3.0),
            torch.full_like(kwargs["pre_mix"], 4.0),
        )

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "mhc_pre_sinkhorn_backward_v2", mhc_pre_sinkhorn_backward_v2, raising=False
    )
    return calls


def _leaf_operands(batch, seq, dim, *, premix=False):
    """Build the four differentiable operands plus the optional mix leaf.

    The premix form feeds ``[B, S, hc, D]`` streams (V4.1) and a ``[B, S, hc]``
    cross-layer mix; the nine-argument form feeds ``[B, S, D]`` and no mix.
    ``pre_mix`` stays bfloat16 while the stand-in emits float32 ``h_pre``, so the
    backward has to zero-fill ``grad_pre`` from the output, not from this leaf.
    """
    n = 2
    shape = (batch, seq, n, dim) if premix else (batch, seq, dim)
    x = torch.randn(shape, requires_grad=True)
    phi = torch.randn((2 + n) * n, dim * n, requires_grad=True)
    alpha = torch.randn(3, requires_grad=True)
    bias = torch.randn((2 + n) * n, requires_grad=True)
    if not premix:
        return n, x, phi, alpha, bias
    pre_mix = torch.rand(batch, seq, n, dtype=torch.bfloat16, requires_grad=True)
    return n, x, phi, alpha, bias, pre_mix


def _declare_op(namespace, schema):
    """Register ``mhc_pre_sinkhorn`` with ``schema`` and a CPU stand-in kernel."""
    lib = torch.library.Library(namespace, "FRAGMENT")
    lib.define(schema)

    def mhc_pre_sinkhorn(
        x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, out_flag, pre_mix=None, enable_hf32=True
    ):
        n = hc_mult
        # ``[B, S, D]`` for the nine-argument form, ``[B, S, hc, D]`` with premix.
        lead = x.shape[:-2] if x.dim() == 4 else x.shape[:-1]
        # Collapse the stream axis only when the caller passes the hc streams.
        h_in = x[..., 0, :].clone() if x.dim() == 4 else x.clone()
        saved = (
            torch.full((*lead, n), _SAVED_OUTPUT_VALUES[0]),
            torch.full((*lead, n * n + 2 * n), _SAVED_OUTPUT_VALUES[1]),
            torch.full((*lead, 1), _SAVED_OUTPUT_VALUES[2]),
            torch.full((2 * num_iters, *lead, n), _SAVED_OUTPUT_VALUES[3]),
            torch.full((2 * num_iters, *lead, n, n), _SAVED_OUTPUT_VALUES[4]),
        )
        return h_in, torch.ones(*lead, n), torch.ones(*lead, n * n), *saved

    lib.impl("mhc_pre_sinkhorn", mhc_pre_sinkhorn, "CPU")
    _LIBRARIES.append(lib)


def _register(namespace):
    torch.library.register_autograd(
        f"{namespace}::mhc_pre_sinkhorn",
        mhc_ops._mhc_pre_sinkhorn_autograd_backward,
        setup_context=mhc_ops._mhc_pre_sinkhorn_setup_context,
    )


def _run_registered_op(namespace, schema, backward_calls):
    _declare_op(namespace, schema)
    _register(namespace)

    n, x, phi, alpha, bias = _leaf_operands(2, 3, 8)

    # ``numIters``, ``hcEps`` and ``normEps`` all differ so the assertions below
    # can tell a shifted operand apart from the intended one.
    outputs = getattr(torch.ops, namespace).mhc_pre_sinkhorn(x, phi, alpha, bias, n, 3, 1e-6, 2e-6, True)
    assert len(outputs) == 8
    sum(output.sum() for output in outputs).backward()

    # ``hcEps`` still lives at index 6 of the positional prefix, whatever the
    # optional tail looks like; the saved operands keep their documented order.
    assert len(backward_calls) == 1
    (call,) = backward_calls
    assert call[12] == pytest.approx(1e-6)
    assert torch.equal(call[3], x.detach())
    for offset, value in enumerate(_SAVED_OUTPUT_VALUES):
        saved = call[7 + offset]
        assert torch.equal(saved, torch.full_like(saved, value))

    # Each gradient lands on the input it was produced for.
    assert torch.equal(x.grad, torch.zeros_like(x))
    assert torch.equal(phi.grad, torch.ones_like(phi))
    assert torch.equal(alpha.grad, torch.full_like(alpha, 2.0))
    assert torch.equal(bias.grad, torch.full_like(bias, 3.0))


def _run_premix_op(namespace, schema, premix_backward_calls):
    _declare_op(namespace, schema)
    _register(namespace)

    n, x, phi, alpha, bias, pre_mix = _leaf_operands(2, 3, 8, premix=True)

    outputs = getattr(torch.ops, namespace).mhc_pre_sinkhorn(x, phi, alpha, bias, n, 3, 1e-6, 2e-6, True, pre_mix)
    assert len(outputs) == 8
    # ``h_pre`` feeds the next sub-layer, so the graph must keep it alive.
    assert outputs[3].requires_grad
    sum(output.sum() for output in outputs).backward()

    # The premix path answers with the v2 formula and forwards the cross-layer
    # mix plus the gradient arriving at the exported ``pre``.
    assert len(premix_backward_calls) == 1
    (call, kwargs) = premix_backward_calls[0]
    assert len(call) == 12
    assert kwargs["pre_mix"] is not None and torch.equal(kwargs["pre_mix"].detach(), pre_mix.detach())
    assert kwargs["grad_pre"].shape == pre_mix.shape
    assert kwargs["hc_eps"] == pytest.approx(1e-6)

    assert torch.equal(x.grad, torch.zeros_like(x))
    assert torch.equal(phi.grad, torch.ones_like(phi))
    assert torch.equal(alpha.grad, torch.full_like(alpha, 2.0))
    assert torch.equal(bias.grad, torch.full_like(bias, 3.0))
    # ``gradPremix`` rides back to the operand itself.
    assert torch.equal(pre_mix.grad, torch.full_like(pre_mix, 4.0))


def test_setup_context_accepts_keyword_only_inputs():
    """torch passes keyword-only args by name, next to the positional ones."""

    class _Context:
        def save_for_backward(self, *tensors):
            self.saved = tensors

        def set_materialize_grads(self, enabled):
            self.materialize_grads = enabled

        def mark_non_differentiable(self, *tensors):
            self.non_differentiable = tensors

    ctx = _Context()
    inputs = [torch.zeros(1) for _ in range(4)] + [2, 3, 1e-6, 2e-6, True, None]
    output = [torch.zeros(1) for _ in range(8)]
    mhc_ops._mhc_pre_sinkhorn_setup_context(
        ctx=ctx,
        inputs=inputs,
        keyword_only_inputs={"enable_hf32": True},
        output=output,
    )

    assert ctx.hc_eps == pytest.approx(1e-6)
    assert ctx.num_inputs == 10
    assert ctx.has_premix is False
    assert len(ctx.saved) == 9
    # The trailing five outputs are backward-only bookkeeping: the
    # registration must stop PyTorch from materializing their gradients.
    assert ctx.materialize_grads is False
    assert ctx.non_differentiable == tuple(output[3:])


@pytest.mark.parametrize(
    "namespace,schema",
    [
        pytest.param("tnt_mhc_legacy", LEGACY_SCHEMA, id="legacy"),
        pytest.param("tnt_mhc_keyword_only", KEYWORD_ONLY_SCHEMA, id="keyword_only"),
    ],
)
def test_autograd_registration_matches_schema_convention(namespace, schema, backward_calls):
    _run_registered_op(namespace, schema, backward_calls)


@pytest.mark.parametrize(
    "namespace,schema",
    [
        pytest.param("tnt_mhc_premix", PREMIX_SCHEMA, id="premix"),
        # The shipped 2026-11 schema also declares the keyword-only ``enable_hf32``.
        pytest.param("tnt_mhc_premix_kwonly", KEYWORD_ONLY_SCHEMA, id="keyword_only"),
    ],
)
def test_premix_form_registers_the_v2_backward(namespace, schema, premix_backward_calls):
    _run_premix_op(namespace, schema, premix_backward_calls)


def test_premix_backward_zero_fills_the_unused_pre_export(premix_backward_calls):
    """``grad_pre`` follows the exported ``h_pre``, not the incoming ``pre_mix``."""
    _declare_op("tnt_mhc_premix_zero", PREMIX_SCHEMA)
    _register("tnt_mhc_premix_zero")

    n, x, phi, alpha, bias, pre_mix = _leaf_operands(2, 3, 8, premix=True)
    assert pre_mix.dtype is torch.bfloat16

    outputs = torch.ops.tnt_mhc_premix_zero.mhc_pre_sinkhorn(x, phi, alpha, bias, n, 3, 1e-6, 2e-6, True, pre_mix)
    # Leave ``h_pre`` unused downstream so the backward has to stand zeros in.
    (outputs[0].sum() + outputs[1].sum() + outputs[2].sum()).backward()

    (_, kwargs) = premix_backward_calls[0]
    grad_pre = kwargs["grad_pre"]
    assert grad_pre.shape == outputs[3].shape
    assert grad_pre.dtype is outputs[3].dtype
    assert torch.count_nonzero(grad_pre) == 0


def test_premix_backward_turns_an_empty_grad_premix_into_none(monkeypatch):
    """An empty ``gradPremix`` means "no gradient", which autograd wants as None."""

    def mhc_pre_sinkhorn_backward_v2(*args, **kwargs):
        x, phi, alpha, bias = args[3:7]
        return (
            torch.zeros_like(x),
            torch.ones_like(phi),
            torch.full_like(alpha, 2.0),
            torch.full_like(bias, 3.0),
            torch.empty(0),
        )

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "mhc_pre_sinkhorn_backward_v2", mhc_pre_sinkhorn_backward_v2, raising=False
    )
    _declare_op("tnt_mhc_premix_empty", PREMIX_SCHEMA)
    _register("tnt_mhc_premix_empty")

    n, x, phi, alpha, bias, pre_mix = _leaf_operands(2, 3, 8, premix=True)
    outputs = torch.ops.tnt_mhc_premix_empty.mhc_pre_sinkhorn(x, phi, alpha, bias, n, 3, 1e-6, 2e-6, True, pre_mix)
    sum(output.sum() for output in outputs).backward()

    assert pre_mix.grad is None


def test_premix_backward_forwards_the_run_wide_hf32_switch(monkeypatch, premix_backward_calls):
    """The backward follows ``allow_hf32()`` instead of the schema default."""
    monkeypatch.setattr(mhc_ops, "allow_hf32", lambda: True)
    _declare_op("tnt_mhc_premix_hf32", PREMIX_SCHEMA)
    _register("tnt_mhc_premix_hf32")

    n, x, phi, alpha, bias, pre_mix = _leaf_operands(2, 3, 8, premix=True)
    outputs = torch.ops.tnt_mhc_premix_hf32.mhc_pre_sinkhorn(x, phi, alpha, bias, n, 3, 1e-6, 2e-6, True, pre_mix)
    sum(output.sum() for output in outputs).backward()

    (_, kwargs) = premix_backward_calls[0]
    assert kwargs["enable_hf32"] is True
