# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapter contracts for the V4.1 mHC fused modules.

Selection/isolation via the real debug model; arithmetic contracts run on
CPU with the fused kernels replaced by reference implementations.  The
kernel mocks prove the adapter feeds the kernels the documented operands
and keeps the autograd chain connected; NPU kernel execution is validated
on the target hardware (see the verification records).
"""

import pytest
import torch
from torchtitan.config import OverrideConfig
from torchtitan.config.override import apply_overrides

from torchtitan_npu.models.deepseek_v4_1 import build_model_config
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre

MHC_POST_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post"
MHC_SINKHORN_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn"
MHC_PREMIX_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix"


def _has_premix_backward_v2() -> bool:
    """Whether this CANN build registers the premix v2 backward.

    The rejection test below exercises the *missing-operator* shape, which only
    exists on the CPU mock (``conftest`` never fakes
    ``mhc_pre_sinkhorn_backward_v2``).  A real CANN build legitimately provides
    it, so the guard must not raise there.
    """
    namespace = getattr(torch.ops, "cann_ops_transformer", None)
    return namespace is not None and getattr(namespace, "mhc_pre_sinkhorn_backward_v2", None) is not None


@pytest.fixture(autouse=True)
def isolated_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield


class TestMHcAdapters:
    def test_override_selects_and_preserves_config(self):
        cfg = build_model_config("deepseek_v4_1_debugmodel")
        reference = build_model_config("deepseek_v4_1_debugmodel")
        apply_overrides(
            OverrideConfig(imports=[MHC_POST_OVERRIDE, MHC_SINKHORN_OVERRIDE]),
            cfg,
        )
        from torchtitan_npu.override.deepseek_v4_1.mhc import AscV41HcPost, AscV41HcPre

        for layer, ref_layer in zip(cfg.layers[:6], reference.layers[:6], strict=True):
            assert isinstance(layer.hc_post, AscV41HcPost.Config)
            assert isinstance(layer.hc_attn_pre, AscV41HcPre.Config)
            # the fused configs are pure replacements: every declared field
            # keeps the reference value
            for field in ("hc_mult", "dim", "sinkhorn_iters", "hc_eps", "norm_eps"):
                assert getattr(layer.hc_attn_pre, field) == getattr(ref_layer.hc_attn_pre, field)

    def test_hc_post_matches_reference_arithmetic(self, monkeypatch):
        import torch as torch_mod

        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        reference = HcPost.Config().build()
        fused_module = fused.AscV41HcPost.Config().build()
        T, D, n = 5, 8, 4
        y = torch.randn(T, D, dtype=torch.bfloat16)
        residual = torch.randn(T, n, D, dtype=torch.bfloat16)
        post = torch.rand(T, n, dtype=torch.float32)
        comb = torch.rand(T, n, n, dtype=torch.float32)

        def mhc_post(residual, comb, y, post):
            out = post.unsqueeze(-1) * y.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=-3)
            return out.type_as(y)

        monkeypatch.setattr(torch_mod.ops.cann_ops_transformer, "mhc_post", mhc_post)

        # Forward and backward both flow through the mocked kernel unchanged:
        # same values, same gradients on every operand.
        ref_inputs = [t.detach().clone().requires_grad_(True) for t in (y, residual, post, comb)]
        fused_inputs = [t.detach().clone().requires_grad_(True) for t in (y, residual, post, comb)]
        expected = reference(*ref_inputs)
        actual = fused_module(*fused_inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        actual.backward(grad)
        for ref_t, fused_t, name in zip(ref_inputs, fused_inputs, ("y", "residual", "post", "comb"), strict=True):
            assert ref_t.grad is not None and fused_t.grad is not None, name
            torch.testing.assert_close(fused_t.grad, ref_t.grad, rtol=1e-5, atol=1e-6)

    def test_hc_post_passes_folded_token_shapes_to_kernel(self, monkeypatch):
        import torch as torch_mod

        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        fused_module = fused.AscV41HcPost.Config().build()
        T, D, n = 5, 8, 4
        y_folded = torch.randn(T, D, dtype=torch.bfloat16)
        residual = torch.randn(T, n, D, dtype=torch.bfloat16)
        post = torch.rand(T, n, dtype=torch.float32)
        comb = torch.rand(T, n, n, dtype=torch.float32)
        expected = HcPost.Config().build()(y_folded, residual, post, comb)

        received = []

        def mhc_post(x, h_res, h_out, h_post):
            received.append(tuple(t.dim() for t in (x, h_res, h_out, h_post)))
            out = h_post.unsqueeze(-1) * h_out.unsqueeze(-2) + torch.sum(h_res.unsqueeze(-1) * x.unsqueeze(-2), dim=-3)
            return out.type_as(h_out)

        monkeypatch.setattr(torch_mod.ops.cann_ops_transformer, "mhc_post", mhc_post)
        actual = fused_module(y_folded, residual, post, comb)
        assert received[0] == (3, 3, 2, 2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_split_sinkhorn_matches_reference_and_feeds_kernel(self, monkeypatch):
        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        reference = HcPre.Config(dim=8).build()
        module = fused.AscV41HcPre.Config(dim=8).build()
        with torch.no_grad():
            for parameter in reference.parameters():
                torch.nn.init.trunc_normal_(parameter, std=0.02)
        module.load_state_dict(reference.state_dict())
        n = module.hc_mult

        calls = []

        def sinkhorn(comb, *, eps, num_iters, out_flag):
            # Differentiable CPU stand-in mirroring the reference's balancing:
            # proving the adapter connects the graph, not the native kernel.
            calls.append((eps, num_iters, out_flag))
            row_max = comb.max(dim=-1, keepdim=True).values
            out = torch.exp(comb - row_max)
            out = out / out.sum(dim=-1, keepdim=True) + eps
            out = out / (out.sum(dim=-2, keepdim=True) + eps)
            for _ in range(num_iters - 1):
                out = out / (out.sum(dim=-1, keepdim=True) + eps)
                out = out / (out.sum(dim=-2, keepdim=True) + eps)
            return out, None, None

        monkeypatch.setattr(fused.torch_npu, "npu_mhc_sinkhorn", sinkhorn)

        B, T = 2, 3
        mixes = torch.randn(B, T, 2 * n + n * n, requires_grad=True)
        ref_mixes = mixes.detach().clone().requires_grad_(True)
        ref_pre, ref_post, ref_comb = reference._split_sinkhorn(ref_mixes)
        pre, post, comb = module._split_sinkhorn(mixes)

        # pre/post keep the reference arithmetic exactly; comb matches the
        # stand-in's balancing (same math as the reference), and the kernel
        # received the documented iteration knobs.
        torch.testing.assert_close(pre, ref_pre, rtol=0, atol=0)
        torch.testing.assert_close(post, ref_post, rtol=0, atol=0)
        torch.testing.assert_close(comb, ref_comb, rtol=1e-6, atol=1e-7)
        assert calls[0] == (module.hc_eps, module.sinkhorn_iters, 1)

        # the gradient connection: identical backward through both paths
        (pre.sum() + post.sum() + comb.sum()).backward()
        (ref_pre.sum() + ref_post.sum() + ref_comb.sum()).backward()
        torch.testing.assert_close(mixes.grad, ref_mixes.grad, rtol=1e-5, atol=1e-7)

    def test_premix_override_applies_when_the_operator_is_available(self, monkeypatch):
        """The A5 recipe's default entry replaces both HcPre nodes."""
        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused
        from torchtitan_npu.override.deepseek_v4_1.mhc import AscV41HcPrePremix

        # The CPU mock carries the legacy nine-argument operator; the factory's
        # own rejection paths are exercised by the test below.
        monkeypatch.setattr(fused, "_require_premix_operator", lambda: None)

        cfg = build_model_config("deepseek_v4_1_debugmodel")
        apply_overrides(OverrideConfig(imports=[MHC_PREMIX_OVERRIDE]), cfg)

        for layer in cfg.layers[:6]:
            assert isinstance(layer.hc_attn_pre, AscV41HcPrePremix.Config)
            assert isinstance(layer.hc_ffn_pre, AscV41HcPrePremix.Config)

    @pytest.mark.cpu
    @pytest.mark.skipif(
        _has_premix_backward_v2(),
        reason="CPU-only: simulates a CANN build without "
        "mhc_pre_sinkhorn_backward_v2, which a real CANN build registers",
    )
    def test_premix_override_rejects_older_cann_builds(self, monkeypatch):
        """A nine-argument schema or a missing v2 backward fails at build time."""
        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        monkeypatch.setattr(fused, "schema_arguments", lambda op: frozenset({"x", "phi"}))
        cfg = build_model_config("deepseek_v4_1_debugmodel")
        with pytest.raises(RuntimeError, match="use mhc.asc_sinkhorn"):
            apply_overrides(OverrideConfig(imports=[MHC_PREMIX_OVERRIDE]), cfg)

        # The unified forward advertises ``pre_mix`` but the v2 backward is absent
        # on the CPU mock, which is the other rejected build shape.
        monkeypatch.undo()
        monkeypatch.setattr(fused, "schema_arguments", lambda op: frozenset({"x", "pre_mix"}))
        cfg = build_model_config("deepseek_v4_1_debugmodel")
        with pytest.raises(RuntimeError, match="use mhc.asc_sinkhorn"):
            apply_overrides(OverrideConfig(imports=[MHC_PREMIX_OVERRIDE]), cfg)

    def test_premix_adapter_probes_hf32_once_at_construction(self, monkeypatch):
        """``torch.compile`` cannot read the schema per call, so probe at build time."""
        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        monkeypatch.setattr(fused, "schema_arguments", lambda op: frozenset({"x", "pre_mix", "enable_hf32"}))
        assert fused.AscV41HcPrePremix.Config(dim=8).build()._accepts_hf32 is True

        # The shipped schema leaves HF32 to the dispatch: stay silent.
        monkeypatch.setattr(fused, "schema_arguments", lambda op: frozenset({"x", "pre_mix"}))
        assert fused.AscV41HcPrePremix.Config(dim=8).build()._accepts_hf32 is False

        # An unreadable schema must not turn into an unexpected keyword argument.
        monkeypatch.setattr(fused, "schema_arguments", lambda op: None)
        assert fused.AscV41HcPrePremix.Config(dim=8).build()._accepts_hf32 is False

    @pytest.mark.parametrize("accepts_hf32", [False, True])
    def test_premix_adapter_feeds_the_kernel_in_one_call(self, monkeypatch, accepts_hf32):
        """The fused entry replaces forward outright: mix in, collapse out."""
        import torch as torch_mod

        from torchtitan_npu.override.deepseek_v4_1 import mhc as fused

        arguments = frozenset({"x", "pre_mix", "enable_hf32"}) if accepts_hf32 else frozenset({"x", "pre_mix"})
        monkeypatch.setattr(fused, "schema_arguments", lambda op: arguments)
        monkeypatch.setattr(fused, "allow_hf32", lambda: True)

        reference = HcPre.Config(dim=8).build()
        with torch.no_grad():
            for parameter in reference.parameters():
                torch.nn.init.trunc_normal_(parameter, std=0.02)
        module = fused.AscV41HcPrePremix.Config(dim=8).build()
        module.load_state_dict(reference.state_dict())

        tokens, dim, n = 5, 8, module.hc_mult
        x = torch.randn(tokens, n, dim, dtype=torch.bfloat16)
        pre_mix = torch.full((tokens, n), 0.25, dtype=torch.float32)
        # Deliberately different from ``pre_mix`` so a swapped return order shows.
        kernel_pre = 0.75
        seen = {}

        def premix_op(x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, out_flag, premix, **hf32_kwargs):
            seen["premix"] = premix
            seen["out_flag"] = out_flag
            seen["hf32_kwargs"] = hf32_kwargs
            pre = torch.full((tokens, n), kernel_pre, dtype=torch.float32)
            post = torch.ones(tokens, n, dtype=torch.float32)
            comb = torch.full((tokens, n, n), 1.0 / n, dtype=torch.float32)
            hin = torch.sum(pre.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
            empty = torch.empty(0)
            return (hin, post, comb.reshape(tokens, n * n), pre, empty, empty, empty, empty)

        monkeypatch.setattr(torch_mod.ops.cann_ops_transformer, "mhc_pre_sinkhorn", premix_op)

        y, pre, post, comb = module(x, pre_mix)

        assert seen["premix"] is pre_mix
        assert seen["out_flag"] is True
        # ``enable_hf32`` is only passed when the installed schema declares it.
        assert seen["hf32_kwargs"] == ({"enable_hf32": True} if accepts_hf32 else {})
        # The exported ``pre`` must be the kernel's ``h_pre``, not the input mix.
        torch.testing.assert_close(pre, torch.full((tokens, n), kernel_pre), rtol=0, atol=0)
        torch.testing.assert_close(pre_mix, torch.full((tokens, n), 0.25), rtol=0, atol=0)
        expected_y = torch.sum(torch.full((tokens, n), kernel_pre).unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
        torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
        assert comb.shape == (tokens, n, n)
