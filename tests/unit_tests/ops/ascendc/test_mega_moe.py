# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for ``torchtitan_npu::npu_mega_moe``.

The analytic backward is exercised with float64 CPU stand-ins for the NPU
transport kernels (token permute/unpermute and re-routing) and the grouped
matmul, then compared against an independent autograd reference of the same
absorbed MoE. The CANN kernels and the EP exchange are covered by the
multi-rank NPU smoke test instead.
"""

import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode


def _install_cann_stub():
    """Make ``cann_ops_transformer.ops.mc2.mega_moe`` importable on CPU.

    The shared conftest already installs a recorder for ``cann_ops_transformer``
    in the pytest process; spawned workers start fresh and get the minimal
    module graph here.
    """
    if "cann_ops_transformer" not in sys.modules:
        cann = types.ModuleType("cann_ops_transformer")
        cann.ops = types.ModuleType("cann_ops_transformer.ops")
        sys.modules["cann_ops_transformer"] = cann
        sys.modules["cann_ops_transformer.ops"] = cann.ops
    cann = sys.modules["cann_ops_transformer"]
    vendor = types.ModuleType("cann_ops_transformer.ops.mc2.mega_moe")

    def _vendor_forward(x, topk_ids, topk_weights, l1_weights, l2_weights, buffer, **kwargs):
        # The metadata the op contract exposes; the CANN kernel itself needs an NPU.
        return torch.empty_like(x), x.new_empty((len(l1_weights),), dtype=torch.int32)

    vendor.get_symm_buffer_for_mega_moe = lambda *args, **kwargs: None
    vendor.mega_moe = _vendor_forward
    mc2 = types.ModuleType("cann_ops_transformer.ops.mc2")
    mc2.__path__ = []
    mc2.mega_moe = vendor
    cann.ops.mc2 = mc2
    sys.modules["cann_ops_transformer.ops.mc2"] = mc2
    sys.modules["cann_ops_transformer.ops.mc2.mega_moe"] = vendor


@pytest.fixture(scope="module")
def mega_moe():
    _install_cann_stub()
    import torchtitan_npu.ops.ascendc.mega_moe as ops

    return ops


def _placeholder_handle(mega_moe):
    """Fully populated handle for the CPU fakes; the op never dereferences these objects."""
    return mega_moe.MegaMoeSymmBufferHandle(sym_buffer=object(), ep_group=object(), mega_group=object())


def _fake_single_rank_ep(monkeypatch, mega_moe):
    """Degenerate in-process EP stand-in for the local-math unit tests.

    EP=1 is rejected by ``init_mega_moe_context`` and by the vendor, so these
    tests only exercise the gradient math with identity "collectives"; the
    supported EP>=2 path is covered by ``test_two_rank_backward_matches_reference``.
    """
    monkeypatch.setattr(mega_moe.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(mega_moe, "_functional_all_to_all_single", lambda tensor, **kwargs: tensor)
    return object()


def _token_permute(tokens: torch.Tensor, indices: torch.Tensor):
    """CPU stand-in for ``npu_moe_token_permute``: stable expert-major rows."""
    num_routes = indices.numel()
    order = torch.argsort(indices.reshape(-1), stable=True)
    rows = tokens.repeat_interleave(indices.shape[1], dim=0)
    inverse = torch.empty(num_routes, dtype=torch.int64)
    inverse[order] = torch.arange(num_routes)
    return rows[order], inverse.to(torch.int32)


def _token_unpermute(permuted: torch.Tensor, sorted_indices: torch.Tensor, probs: torch.Tensor | None = None):
    """CPU stand-in for ``npu_moe_token_unpermute``."""
    gathered = permuted[sorted_indices.long()]
    if probs is None:
        return gathered
    num_tokens, top_k = probs.shape
    rows = gathered.reshape(num_tokens, top_k, *permuted.shape[1:])
    scale = probs.reshape(num_tokens, top_k, *([1] * (permuted.dim() - 1)))
    return (rows * scale).sum(dim=1)


def _re_routing(tokens: torch.Tensor, counts: torch.Tensor, per_token_scales: torch.Tensor | None = None):
    """CPU stand-in for ``npu_moe_re_routing``: rank-major rows -> expert-major rows.

    ``counts`` is ``[ep_size, local_experts]``; within each source block the rows
    are already grouped by local expert.
    """
    per_rank = counts.reshape(-1, counts.shape[-1])
    source_bounds = []
    start = 0
    for source in range(per_rank.shape[0]):
        bounds = []
        for local_expert in range(per_rank.shape[1]):
            end = start + int(per_rank[source, local_expert])
            bounds.append((start, end))
            start = end
        source_bounds.append(bounds)
    order = torch.tensor(
        [index for local_expert in range(per_rank.shape[1]) for source in range(per_rank.shape[0])
         for index in range(*source_bounds[source][local_expert])],
        dtype=torch.int64,
    )
    scales = None if per_token_scales is None else per_token_scales[order]
    return tokens[order], scales, torch.argsort(order).to(torch.int32), per_rank.sum(0).to(torch.int64)


def _grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None = None):
    """CPU stand-in for ``torch._grouped_mm``: split rows of ``a`` (or the contracted dim)."""
    ends = offs.tolist()
    start = 0
    if mat_b.dim() == 3:
        outputs = []
        for expert, end in enumerate(ends):
            outputs.append(mat_a[start:end] @ mat_b[expert])
            start = end
        return torch.cat(outputs, dim=0)
    outputs = []
    for end in ends:
        outputs.append(mat_a[:, start:end] @ mat_b[start:end])
        start = end
    return torch.stack(outputs)


def _swiglu_reference(gate: torch.Tensor, up: torch.Tensor, clamp: float):
    if clamp > 0:
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
    return F.silu(gate) * up


def _shared_reference(x: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, clamp: float):
    """Stock shared weights: ``(2, F, D)``/``(S, 2, F, D)`` and ``(D, F)``/``(S, D, F)``."""
    l1_gate_up = s1.flatten(0, 1) if s1.dim() == 3 else s1.flatten(1, 2)
    if s1.dim() == 3:
        gate, up = (x @ l1_gate_up.transpose(-1, -2)).chunk(2, dim=-1)
        return _swiglu_reference(gate, up, clamp) @ s2.transpose(-1, -2)
    output = 0.0
    for expert in range(s1.shape[0]):
        gate, up = (x @ l1_gate_up[expert].transpose(-1, -2)).chunk(2, dim=-1)
        output = output + _swiglu_reference(gate, up, clamp) @ s2[expert].transpose(-1, -2)
    return output


def _forward_reference(x, ids, weights, l1, l2, clamp, shared):
    """Absorbed MoE over stock weights: score scales the SwiGLU output before ``w2``.

    Accepts the stacked ``(E, 2, F, D)``/``(E, D, F)`` or the one-expert
    ``(2, F, D)``/``(D, F)`` routed forms.
    """
    num_tokens, top_k = ids.shape
    routes = ids.reshape(-1)
    l1_gate_up = l1.flatten(-3, -2)  # (..., 2F, D)
    if l1_gate_up.dim() == 2:
        l1_gate_up = l1_gate_up.unsqueeze(0)
    if l2.dim() == 2:
        l2 = l2.unsqueeze(0)
    rows = x.repeat_interleave(top_k, dim=0)
    gate, up = torch.einsum("rd,red->re", rows, l1_gate_up[routes]).chunk(2, dim=-1)
    scaled = _swiglu_reference(gate, up, clamp) * weights.reshape(-1, 1)
    out = torch.einsum("rf,rdf->rd", scaled, l2[routes])
    y = out.reshape(num_tokens, top_k, -1).sum(dim=1)
    s1, s2 = shared
    return y + _shared_reference(x, s1, s2, clamp)


def test_fake_output_shapes(mega_moe):
    num_tokens, dim, hidden, top_k, num_experts = 8, 16, 12, 2, 2
    with FakeTensorMode():
        x = torch.empty((num_tokens, dim))
        topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int32)
        topk_weights = torch.empty((num_tokens, top_k))
        l1 = torch.empty((num_experts, 2, hidden, dim))
        l2 = torch.empty((num_experts, dim, hidden))
        handle = _placeholder_handle(mega_moe)
        y, counts = torch.ops.torchtitan_npu.npu_mega_moe(
            x, topk_ids, topk_weights, l1, l2, handle, None, None, "swiglu", None
        )
        y_single, counts_single = torch.ops.torchtitan_npu.npu_mega_moe(
            x,
            topk_ids,
            topk_weights,
            torch.empty((2, hidden, dim)),
            torch.empty((dim, hidden)),
            handle,
            None,
            None,
            "swiglu",
            None,
        )
    assert y.shape == x.shape
    assert counts.shape == (num_experts,)
    assert counts.dtype == torch.int32
    # The one-expert routed form still reports a single local expert.
    assert y_single.shape == x.shape
    assert counts_single.shape == (1,)


def test_platform_probe_does_not_cache_failure(mega_moe, monkeypatch):
    """A probe without a device must not stick; a later successful probe is cached."""
    import torch_npu

    monkeypatch.setattr(mega_moe, "_KFC_PLATFORM", None)
    probes = []

    def fake_get_device_name(*args, **kwargs):
        probes.append(1)
        if len(probes) == 1:
            raise RuntimeError("no device selected yet")
        return "Ascend910B"

    monkeypatch.setattr(torch_npu.npu, "get_device_name", fake_get_device_name)

    assert mega_moe._detect_kfc_platform() is False
    assert mega_moe._detect_kfc_platform() is True
    assert mega_moe._detect_kfc_platform() is True
    assert len(probes) == 2


@pytest.mark.parametrize("kfc", [True, False])
def test_forward_weight_orientation_follows_platform(mega_moe, monkeypatch, kfc):
    """A2/A3 build contiguous ``(in, out)`` weights; other platforms pass stock."""
    num_tokens, dim, hidden, top_k, num_experts = 4, 8, 6, 1, 2
    x = torch.randn(num_tokens, dim)
    topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int32)
    topk_weights = torch.rand(num_tokens, top_k)
    l1 = torch.randn(num_experts, 2, hidden, dim)
    l2 = torch.randn(num_experts, dim, hidden)
    shared_l1 = torch.randn(2, hidden, dim)
    shared_l2 = torch.randn(dim, hidden)

    captured = {}

    def fake_vendor(*args, **kwargs):
        captured["l1"] = args[3]
        captured["l2"] = args[4]
        captured["shared_l1"] = kwargs["shared_l1_weights"]
        captured["shared_l2"] = kwargs["shared_l2_weights"]
        return torch.empty_like(x), x.new_empty((num_experts,), dtype=torch.int32)

    monkeypatch.setattr(mega_moe, "_detect_kfc_platform", lambda: kfc)
    monkeypatch.setattr(mega_moe._vendor_mega_moe, "mega_moe", fake_vendor)

    mega_moe._npu_mega_moe_impl(
        x,
        topk_ids,
        topk_weights,
        l1,
        l2,
        _placeholder_handle(mega_moe),
        shared_l1,
        shared_l2,
        None,
        None,
    )

    if kfc:
        assert [tuple(t.shape) for t in captured["l1"]] == [(dim, 2 * hidden)] * num_experts
        assert [tuple(t.shape) for t in captured["l2"]] == [(hidden, dim)] * num_experts
        assert [tuple(t.shape) for t in captured["shared_l1"]] == [(dim, 2 * hidden)]
        assert [tuple(t.shape) for t in captured["shared_l2"]] == [(hidden, dim)]
        assert all(t.is_contiguous() for t in (*captured["l1"], *captured["l2"]))
        assert torch.equal(captured["l1"][0], l1[0].flatten(0, 1).transpose(-1, -2))
    else:
        assert [tuple(t.shape) for t in captured["l1"]] == [(2 * hidden, dim)] * num_experts
        assert [tuple(t.shape) for t in captured["l2"]] == [(dim, hidden)] * num_experts
        assert [tuple(t.shape) for t in captured["shared_l1"]] == [(2 * hidden, dim)]
        assert [tuple(t.shape) for t in captured["shared_l2"]] == [(dim, hidden)]
        assert torch.equal(captured["l1"][0], l1[0].flatten(0, 1))


def test_unsupported_activation_raises(mega_moe):
    handle = _placeholder_handle(mega_moe)
    with pytest.raises(ValueError, match="swiglu"):
        mega_moe._npu_mega_moe_impl(
            torch.empty(2, 4),
            torch.empty(2, 1, dtype=torch.int32),
            torch.empty(2, 1),
            torch.empty(4, 4),
            torch.empty(2, 4),
            handle,
            None,
            None,
            "gelu",
            None,
        )


def test_mixed_weight_forms_raise(mega_moe):
    """Routed and shared weights must each be all-stacked or all-single-expert."""
    handle = _placeholder_handle(mega_moe)
    x = torch.empty(2, 4)
    topk_ids = torch.zeros(2, 1, dtype=torch.int32)
    topk_weights = torch.rand(2, 1)
    routed_l1_stacked = torch.empty(2, 2, 6, 4)  # (E, 2, F, D)
    routed_l2_stacked = torch.empty(2, 4, 6)  # (E, D, F)
    routed_l1_single = torch.empty(2, 6, 4)  # (2, F, D)
    routed_l2_single = torch.empty(4, 6)  # (D, F)

    with pytest.raises(ValueError, match="Routed weights"):
        mega_moe._npu_mega_moe_impl(
            x, topk_ids, topk_weights, routed_l1_stacked, routed_l2_single, handle, None, None, None, None
        )
    with pytest.raises(ValueError, match="Routed weights"):
        mega_moe._npu_mega_moe_impl(
            x, topk_ids, topk_weights, routed_l1_single, routed_l2_stacked, handle, None, None, None, None
        )
    # Stacked routed forms must agree on E.
    with pytest.raises(ValueError, match="Routed weights"):
        mega_moe._npu_mega_moe_impl(
            x, topk_ids, topk_weights, routed_l1_stacked, torch.empty(3, 4, 6), handle, None, None, None, None
        )
    # The gate/up projection axis is 2 in both routed forms.
    with pytest.raises(ValueError, match="Routed weights"):
        mega_moe._npu_mega_moe_impl(
            x, topk_ids, topk_weights, torch.empty(2, 3, 6, 4), routed_l2_stacked, handle, None, None, None, None
        )
    with pytest.raises(ValueError, match="Routed weights"):
        mega_moe._npu_mega_moe_impl(
            x, topk_ids, topk_weights, torch.empty(3, 6, 4), routed_l2_single, handle, None, None, None, None
        )
    with pytest.raises(ValueError, match="Shared weights"):
        mega_moe._npu_mega_moe_impl(
            x,
            topk_ids,
            topk_weights,
            routed_l1_stacked,
            routed_l2_stacked,
            handle,
            torch.empty(2, 6, 4),
            torch.empty(2, 4, 6),
            None,
            None,
        )
    # Stacked shared forms must agree on S.
    with pytest.raises(ValueError, match="Shared weights"):
        mega_moe._npu_mega_moe_impl(
            x,
            topk_ids,
            topk_weights,
            routed_l1_stacked,
            routed_l2_stacked,
            handle,
            torch.empty(2, 2, 6, 4),
            torch.empty(3, 4, 6),
            None,
            None,
        )
    # The shared gate/up projection axis is 2 too.
    with pytest.raises(ValueError, match="Shared weights"):
        mega_moe._npu_mega_moe_impl(
            x,
            topk_ids,
            topk_weights,
            routed_l1_stacked,
            routed_l2_stacked,
            handle,
            torch.empty(3, 6, 4),
            torch.empty(4, 6),
            None,
            None,
        )
    with pytest.raises(ValueError, match="both set or both None"):
        mega_moe._npu_mega_moe_impl(
            x,
            topk_ids,
            topk_weights,
            routed_l1_stacked,
            routed_l2_stacked,
            handle,
            torch.empty(2, 6, 4),
            None,
            None,
            None,
        )


def test_opcheck_schema_fake_autograd(mega_moe, monkeypatch):
    torch.manual_seed(0)
    num_tokens, dim, hidden, top_k, num_experts = 4, 8, 6, 2, 2
    monkeypatch.setattr(mega_moe.torch_npu, "npu_moe_token_permute", _token_permute)
    monkeypatch.setattr(mega_moe, "npu_moe_token_unpermute", _token_unpermute)
    monkeypatch.setattr(mega_moe, "npu_moe_re_routing", _re_routing)
    monkeypatch.setattr(mega_moe, "_grouped_mm", _grouped_mm)
    args = (
        torch.randn(num_tokens, dim, requires_grad=True),
        torch.zeros(num_tokens, top_k, dtype=torch.int32),
        torch.rand(num_tokens, top_k, requires_grad=True),
        torch.randn(num_experts, 2, hidden, dim, requires_grad=True),
        torch.randn(num_experts, dim, hidden, requires_grad=True),
        _placeholder_handle(mega_moe),
        None,
        None,
        "swiglu",
        None,
    )
    results = torch.library.opcheck(
        torch.ops.torchtitan_npu.npu_mega_moe,
        args,
        test_utils=["test_schema", "test_faketensor", "test_autograd_registration"],
    )
    assert set(results.values()) == {"SUCCESS"}


def test_init_requires_ep_group(mega_moe):
    with pytest.raises(ValueError, match="EP process group"):
        mega_moe.init_mega_moe_context(
            None,
            num_experts=2,
            num_topk=1,
            hidden=4,
            intermediate_hidden=2,
            num_max_tokens_per_rank=8,
        )


def test_init_rejects_single_rank_ep_group(mega_moe, monkeypatch):
    """The vendor rejects EP=1, so init refuses a one-rank group."""
    _patch_init_environment(mega_moe, monkeypatch, kfc=False, vendor_factory=lambda *args, **kwargs: "unused")
    monkeypatch.setattr(mega_moe.dist, "get_process_group_ranks", lambda group: [0])

    with pytest.raises(ValueError, match="at least 2 ranks"):
        _init_context(mega_moe)


def test_init_rejects_experts_not_divisible_by_ep_size(mega_moe, monkeypatch):
    """The backward splits routing counts by EP size; reject a bad count up front."""
    _patch_init_environment(mega_moe, monkeypatch, kfc=False, vendor_factory=lambda *args, **kwargs: "unused")

    with pytest.raises(ValueError, match="divisible by the EP group size"):
        mega_moe.init_mega_moe_context(
            _FakeEpProcessGroup(),
            num_experts=7,
            num_topk=2,
            hidden=16,
            intermediate_hidden=8,
            num_max_tokens_per_rank=32,
        )


class _FakeHcclBackend:
    def get_hccl_comm_name(self, rank: int) -> str:
        return f"fake-comm-{rank}"


class _FakeEpProcessGroup:
    group_name = "fake-ep"

    def _get_backend(self, device):
        return _FakeHcclBackend()


def _patch_init_environment(mega_moe, monkeypatch, *, kfc: bool, vendor_factory):
    """Fake distributed init and vendor buffer creation for ``init_mega_moe_context``."""
    monkeypatch.setattr(mega_moe, "_CONTEXT", None)
    monkeypatch.setattr(mega_moe.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mega_moe.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(mega_moe.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(mega_moe, "_detect_kfc_platform", lambda: kfc)
    monkeypatch.setattr(mega_moe, "_hccl_buffer_size_mb", lambda **kwargs: 200)
    created_groups = []
    destroyed_groups = []

    def fake_new_group(**kwargs):
        group = _FakeEpProcessGroup()
        created_groups.append((group, kwargs))
        return group

    monkeypatch.setattr(mega_moe.dist, "new_group", fake_new_group)
    monkeypatch.setattr(mega_moe.dist, "destroy_process_group", destroyed_groups.append)
    monkeypatch.setattr(mega_moe._vendor_mega_moe, "get_symm_buffer_for_mega_moe", vendor_factory)
    return created_groups, destroyed_groups


def _init_context(mega_moe):
    return mega_moe.init_mega_moe_context(
        _FakeEpProcessGroup(),
        num_experts=8,
        num_topk=2,
        hidden=16,
        intermediate_hidden=8,
        num_max_tokens_per_rank=32,
    )


def test_init_mega_moe_context_creates_kfc_buffer_and_rejects_repeat(mega_moe, monkeypatch):
    vendor_calls = []

    def vendor_factory(group, **kwargs):
        vendor_calls.append(kwargs)
        return "fake-symm-buffer"

    created_groups, destroyed_groups = _patch_init_environment(
        mega_moe, monkeypatch, kfc=True, vendor_factory=vendor_factory
    )

    handle = _init_context(mega_moe)
    assert handle.sym_buffer == "fake-symm-buffer"
    assert isinstance(handle.ep_group, _FakeEpProcessGroup)
    assert len(created_groups) == 1
    _, group_kwargs = created_groups[0]
    # A2/A3 (KFC) borrow the HCCL communicator buffer, so the dedicated group
    # carries the explicit window size.
    assert group_kwargs["pg_options"].hccl_config == {"hccl_buffer_size": 200}
    assert vendor_calls[0]["num_experts"] == 8
    assert mega_moe.mega_moe_context_initialized()

    with pytest.raises(RuntimeError, match="already initialized"):
        _init_context(mega_moe)
    assert not destroyed_groups


def test_destroy_mega_moe_context_releases_buffer_and_group(mega_moe, monkeypatch):
    destroyed = []

    class _FakeBuffer:
        def destroy(self):
            destroyed.append(1)

    created_groups, destroyed_groups = _patch_init_environment(
        mega_moe, monkeypatch, kfc=False, vendor_factory=lambda group, **kwargs: _FakeBuffer()
    )

    _init_context(mega_moe)
    assert mega_moe.mega_moe_context_initialized()

    mega_moe.destroy_mega_moe_context()
    assert destroyed == [1]
    assert len(destroyed_groups) == 1
    assert not mega_moe.mega_moe_context_initialized()

    # Idempotent: the buffer and group are not released twice.
    mega_moe.destroy_mega_moe_context()
    assert destroyed == [1]
    assert len(destroyed_groups) == 1


def test_init_mega_moe_context_non_kfc_skips_buffer_options(mega_moe, monkeypatch):
    created_groups, _ = _patch_init_environment(
        mega_moe, monkeypatch, kfc=False, vendor_factory=lambda group, **kwargs: "fake-symm-buffer"
    )

    _init_context(mega_moe)
    _, group_kwargs = created_groups[0]
    assert "pg_options" not in group_kwargs


def test_init_mega_moe_context_destroys_group_on_failure(mega_moe, monkeypatch):
    def vendor_factory(group, **kwargs):
        raise RuntimeError("vendor buffer failure")

    created_groups, destroyed_groups = _patch_init_environment(
        mega_moe, monkeypatch, kfc=True, vendor_factory=vendor_factory
    )

    with pytest.raises(RuntimeError, match="vendor buffer failure"):
        _init_context(mega_moe)
    assert len(destroyed_groups) == 1
    assert destroyed_groups[0] is created_groups[0][0]
    assert not mega_moe.mega_moe_context_initialized()


@pytest.mark.parametrize("clamp", [0.0, 10.0])
def test_swiglu_matches_autograd(mega_moe, clamp):
    torch.manual_seed(0)
    gate = torch.randn(5, 7, dtype=torch.float64) * 12
    up = torch.randn(5, 7, dtype=torch.float64) * 12
    grad = torch.randn(5, 7, dtype=torch.float64)

    act, gate_clamped, up_clamped = mega_moe._swiglu(gate, up, clamp)
    grad_gate, grad_up = mega_moe._swiglu_backward(grad, gate, up, gate_clamped, up_clamped)

    ref_gate = gate.clone().requires_grad_()
    ref_up = up.clone().requires_grad_()
    ref_act = _swiglu_reference(ref_gate, ref_up, clamp)
    torch.testing.assert_close(act, ref_act)
    expected_gate, expected_up = torch.autograd.grad((ref_act * grad).sum(), [ref_gate, ref_up])
    torch.testing.assert_close(grad_gate, expected_gate)
    torch.testing.assert_close(grad_up, expected_up)


@pytest.mark.parametrize("clamp", [0.0, 0.3])
@pytest.mark.parametrize("stacked", [False, True])
def test_shared_expert_grads_match_autograd(mega_moe, stacked, clamp):
    torch.manual_seed(0)
    num_tokens, dim, hidden = 6, 8, 6
    x = torch.randn(num_tokens, dim, dtype=torch.float64)
    grad_y = torch.randn(num_tokens, dim, dtype=torch.float64)
    # Stock layouts: ``(S, 2, F, D)``/``(S, D, F)`` when stacked, else ``(2, F, D)``/``(D, F)``.
    if stacked:
        s1 = torch.randn(2, 2, hidden, dim, dtype=torch.float64) * 0.1
        s2 = torch.randn(2, dim, hidden, dtype=torch.float64) * 0.1
    else:
        s1 = torch.randn(2, hidden, dim, dtype=torch.float64) * 0.1
        s2 = torch.randn(dim, hidden, dtype=torch.float64) * 0.1

    # The 0.3 clamp sits below the pre-activation range generated above; assert
    # that so the trimmed SwiGLU branch is actually exercised.
    l1_gate_up = s1.flatten(-3, -2)
    if stacked:
        gate_up = torch.bmm(x.unsqueeze(0).expand(s1.shape[0], -1, -1), l1_gate_up.transpose(-1, -2))
    else:
        gate_up = x @ l1_gate_up.transpose(-1, -2)
    gate, up = torch.tensor_split(gate_up, 2, dim=-1)
    if clamp > 0.0:
        assert bool((gate > clamp).any() or (up.abs() > clamp).any())

    grad_l1, grad_l2, grad_x = mega_moe._shared_expert_grads(x, grad_y, s1, s2, clamp)

    ref_x = x.clone().requires_grad_()
    ref_s1 = s1.clone().requires_grad_()
    ref_s2 = s2.clone().requires_grad_()
    expected_x, expected_s1, expected_s2 = torch.autograd.grad(
        (_shared_reference(ref_x, ref_s1, ref_s2, clamp) * grad_y).sum(),
        [ref_x, ref_s1, ref_s2],
    )
    torch.testing.assert_close(grad_x, expected_x)
    torch.testing.assert_close(grad_l1, expected_s1)
    torch.testing.assert_close(grad_l2, expected_s2)


@pytest.mark.parametrize("clamp", [0.0, 0.3])
@pytest.mark.parametrize("expert_stack", [True, False])
def test_backward_matches_reference(mega_moe, monkeypatch, expert_stack, clamp):
    torch.manual_seed(0)
    dtype = torch.float64
    num_tokens, dim, hidden, top_k = 6, 8, 6, 3
    num_experts = 2 if expert_stack else 1

    x = torch.randn(num_tokens, dim, dtype=dtype)
    if expert_stack:
        topk_ids = torch.randint(0, num_experts, (num_tokens, top_k))
    else:
        topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int64)
    topk_weights = torch.rand(num_tokens, top_k, dtype=dtype)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if expert_stack:
        l1 = torch.randn(num_experts, 2, hidden, dim, dtype=dtype) * 0.1
        l2 = torch.randn(num_experts, dim, hidden, dtype=dtype) * 0.1
    else:
        l1 = torch.randn(2, hidden, dim, dtype=dtype) * 0.1
        l2 = torch.randn(dim, hidden, dtype=dtype) * 0.1
    shared_l1 = torch.randn(2, hidden, dim, dtype=dtype) * 0.1
    shared_l2 = torch.randn(dim, hidden, dtype=dtype) * 0.1
    grad_y = torch.randn(num_tokens, dim, dtype=dtype)

    monkeypatch.setattr(mega_moe.torch_npu, "npu_moe_token_permute", _token_permute)
    monkeypatch.setattr(mega_moe, "npu_moe_token_unpermute", _token_unpermute)
    monkeypatch.setattr(mega_moe, "npu_moe_re_routing", _re_routing)
    monkeypatch.setattr(mega_moe, "_grouped_mm", _grouped_mm)

    grad_x, _, grad_scores, grad_l1, grad_l2, _, grad_shared_l1, grad_shared_l2, _, _ = (
        mega_moe._mega_moe_backward_impl(
            x,
            topk_ids,
            topk_weights,
            l1,
            l2,
            grad_y,
            ep_group=_fake_single_rank_ep(monkeypatch, mega_moe),
            activation_clamp=clamp,
            shared_l1_weights=shared_l1,
            shared_l2_weights=shared_l2,
        )
    )

    ref_x = x.clone().requires_grad_()
    ref_scores = topk_weights.clone().requires_grad_()
    ref_l1 = l1.clone().requires_grad_()
    ref_l2 = l2.clone().requires_grad_()
    ref_shared_l1 = shared_l1.clone().requires_grad_()
    ref_shared_l2 = shared_l2.clone().requires_grad_()
    reference = _forward_reference(ref_x, topk_ids, ref_scores, ref_l1, ref_l2, clamp, (ref_shared_l1, ref_shared_l2))
    expected = torch.autograd.grad(
        (reference * grad_y).sum(),
        [ref_x, ref_scores, ref_l1, ref_l2, ref_shared_l1, ref_shared_l2],
    )

    torch.testing.assert_close(grad_x, expected[0])
    # The combine-weight gradient accumulates in fp32 by design.
    torch.testing.assert_close(grad_scores, expected[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad_l1, expected[2])
    torch.testing.assert_close(grad_l2, expected[3])
    torch.testing.assert_close(grad_shared_l1, expected[4])
    torch.testing.assert_close(grad_shared_l2, expected[5])


def test_clamp_changes_backward_grads(mega_moe, monkeypatch):
    """Guard against an inert activation clamp in the end-to-end backward.

    The 0.3 clamp sits below the pre-activation range of these seeded inputs, so
    the clamped and unclamped runs must produce different routed gradients.
    """
    torch.manual_seed(0)
    dtype = torch.float64
    num_tokens, dim, hidden, top_k, num_experts = 6, 8, 6, 3, 2
    x = torch.randn(num_tokens, dim, dtype=dtype)
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k))
    topk_weights = torch.rand(num_tokens, top_k, dtype=dtype)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    l1 = torch.randn(num_experts, 2, hidden, dim, dtype=dtype) * 0.1
    l2 = torch.randn(num_experts, dim, hidden, dtype=dtype) * 0.1
    shared_l1 = torch.randn(2, hidden, dim, dtype=dtype) * 0.1
    shared_l2 = torch.randn(dim, hidden, dtype=dtype) * 0.1
    grad_y = torch.randn(num_tokens, dim, dtype=dtype)

    monkeypatch.setattr(mega_moe.torch_npu, "npu_moe_token_permute", _token_permute)
    monkeypatch.setattr(mega_moe, "npu_moe_token_unpermute", _token_unpermute)
    monkeypatch.setattr(mega_moe, "npu_moe_re_routing", _re_routing)
    monkeypatch.setattr(mega_moe, "_grouped_mm", _grouped_mm)

    def run(clamp):
        return mega_moe._mega_moe_backward_impl(
            x,
            topk_ids,
            topk_weights,
            l1,
            l2,
            grad_y,
            ep_group=_fake_single_rank_ep(monkeypatch, mega_moe),
            activation_clamp=clamp,
            shared_l1_weights=shared_l1,
            shared_l2_weights=shared_l2,
        )

    unclamped = run(0.0)
    clamped = run(0.3)
    assert not torch.equal(unclamped[0], clamped[0])  # grad_x
    assert not torch.equal(unclamped[3], clamped[3])  # grad_l1


def test_bf16_topk_weights_reroute_scales_are_fp32(mega_moe, monkeypatch):
    """Half-precision combine weights are upcast before ``per_token_scales``.

    ``aclnnMoeReRouting`` accepts only fp32/e8m0 scales; bf16/fp16 scores must be
    cast (exactly) or the backward fails with 161002. The re-routing fake records
    the scale dtype it receives.
    """
    torch.manual_seed(0)
    num_tokens, dim, hidden, top_k, num_experts = 6, 8, 6, 2, 2
    x = torch.randn(num_tokens, dim)
    topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int64)
    topk_weights = torch.rand(num_tokens, top_k, dtype=torch.bfloat16)
    l1 = torch.randn(num_experts, 2, hidden, dim)
    l2 = torch.randn(num_experts, dim, hidden)
    shared_l1 = torch.randn(2, hidden, dim)
    shared_l2 = torch.randn(dim, hidden)
    grad_y = torch.randn(num_tokens, dim)

    seen_scales = []

    def spy_re_routing(tokens, counts, per_token_scales=None):
        seen_scales.append(None if per_token_scales is None else per_token_scales.dtype)
        return _re_routing(tokens, counts, per_token_scales)

    monkeypatch.setattr(mega_moe.torch_npu, "npu_moe_token_permute", _token_permute)
    monkeypatch.setattr(mega_moe, "npu_moe_token_unpermute", _token_unpermute)
    monkeypatch.setattr(mega_moe, "npu_moe_re_routing", spy_re_routing)
    monkeypatch.setattr(mega_moe, "_grouped_mm", _grouped_mm)

    grads = mega_moe._mega_moe_backward_impl(
        x,
        topk_ids,
        topk_weights,
        l1,
        l2,
        grad_y,
        ep_group=_fake_single_rank_ep(monkeypatch, mega_moe),
        activation_clamp=0.0,
        shared_l1_weights=shared_l1,
        shared_l2_weights=shared_l2,
    )

    # Stage 5 reroutes the tokens without scales; stage 6 passes the combine
    # weights after the exact half-precision upcast.
    assert seen_scales == [None, torch.float32]
    grad_x, _, grad_scores, grad_l1, grad_l2, _, grad_shared_l1, grad_shared_l2, _, _ = grads
    for grad in (grad_x, grad_l1, grad_l2, grad_shared_l1, grad_shared_l2):
        assert bool(torch.isfinite(grad).all())
    assert grad_scores.dtype == torch.bfloat16


_TWO_RANK_EXPERTS = 4
_EXPERTS_PER_RANK = 2
_TWO_RANK_TOKENS = 6
_TWO_RANK_DIM = 8
_TWO_RANK_HIDDEN = 6
_TWO_RANK_TOP_K = 3
_TWO_RANK_CLAMP = 0.3


def _two_rank_weights():
    """Stock-layout weights shared by both ranks (the model-parallel/DP-replicated part)."""
    generator = torch.Generator().manual_seed(0)
    l1 = torch.randn(_TWO_RANK_EXPERTS, 2, _TWO_RANK_HIDDEN, _TWO_RANK_DIM, generator=generator, dtype=torch.float64)
    l2 = torch.randn(_TWO_RANK_EXPERTS, _TWO_RANK_DIM, _TWO_RANK_HIDDEN, generator=generator, dtype=torch.float64)
    shared_l1 = torch.randn(2, _TWO_RANK_HIDDEN, _TWO_RANK_DIM, generator=generator, dtype=torch.float64)
    shared_l2 = torch.randn(_TWO_RANK_DIM, _TWO_RANK_HIDDEN, generator=generator, dtype=torch.float64)
    return l1 * 0.1, l2 * 0.1, shared_l1 * 0.1, shared_l2 * 0.1


def _two_rank_tokens(rank: int, *, zero_recv: bool = False):
    """Each rank owns a different token shard, as in data-parallel training.

    With ``zero_recv`` every route targets rank 0's experts, so rank 1 receives
    no rows and its routed weight gradients must be exactly zero.
    """
    generator = torch.Generator().manual_seed(100 + rank)
    x = torch.randn(_TWO_RANK_TOKENS, _TWO_RANK_DIM, generator=generator, dtype=torch.float64)
    num_routable_experts = _EXPERTS_PER_RANK if zero_recv else _TWO_RANK_EXPERTS
    topk_ids = torch.randint(0, num_routable_experts, (_TWO_RANK_TOKENS, _TWO_RANK_TOP_K), generator=generator)
    topk_weights = torch.rand(_TWO_RANK_TOKENS, _TWO_RANK_TOP_K, generator=generator, dtype=torch.float64)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    grad_y = torch.randn(_TWO_RANK_TOKENS, _TWO_RANK_DIM, generator=generator, dtype=torch.float64)
    return x, topk_ids, topk_weights, grad_y


def _two_rank_worker(rank: int, rendezvous: str, result_prefix: str, zero_recv: bool):
    _install_cann_stub()
    import torchtitan_npu.ops.ascendc.mega_moe as ops

    ops.torch_npu.npu_moe_token_permute = _token_permute
    ops.npu_moe_token_unpermute = _token_unpermute
    ops.npu_moe_re_routing = _re_routing
    ops._grouped_mm = _grouped_mm

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        x, topk_ids, topk_weights, grad_y = _two_rank_tokens(rank, zero_recv=zero_recv)
        l1, l2, shared_l1, shared_l2 = _two_rank_weights()
        local = slice(rank * _EXPERTS_PER_RANK, (rank + 1) * _EXPERTS_PER_RANK)
        grads = ops._mega_moe_backward_impl(
            x,
            topk_ids,
            topk_weights,
            l1[local].contiguous(),
            l2[local].contiguous(),
            grad_y,
            ep_group=dist.group.WORLD,
            activation_clamp=_TWO_RANK_CLAMP,
            shared_l1_weights=shared_l1,
            shared_l2_weights=shared_l2,
        )
        torch.save(
            {
                "x": grads[0],
                "scores": grads[2],
                "l1": grads[3],
                "l2": grads[4],
                "shared_l1": grads[6],
                "shared_l2": grads[7],
            },
            f"{result_prefix}.{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("zero_recv", [False, True])
def test_two_rank_backward_matches_reference(tmp_path, zero_recv):
    """EP=2 over real gloo all-to-alls: each rank's share matches the reference.

    Token-side gradients are complete on the rank that owns the tokens; routed weight
    gradients accumulate both shards' routes; shared weight gradients are each rank's
    own-token contribution (the caller's data-parallel reduction supplies the rest).
    With ``zero_recv`` every route targets rank 0's experts, so rank 1 receives no
    rows and its routed weight gradients are exactly zero.
    """
    result_prefix = str(tmp_path / "grads")
    mp.spawn(
        _two_rank_worker,
        args=(str(tmp_path / "rendezvous"), result_prefix, zero_recv),
        nprocs=2,
        join=True,
        start_method="spawn",
    )

    l1, l2, shared_l1, shared_l2 = _two_rank_weights()
    expected_x = []
    expected_scores = []
    expected_l1 = torch.zeros_like(l1)
    expected_l2 = torch.zeros_like(l2)
    expected_shared_l1 = []
    expected_shared_l2 = []
    for rank in range(2):
        tokens, topk_ids, topk_weights, grad_y = _two_rank_tokens(rank, zero_recv=zero_recv)
        ref_x = tokens.clone().requires_grad_()
        ref_scores = topk_weights.clone().requires_grad_()
        ref_l1 = l1.clone().requires_grad_()
        ref_l2 = l2.clone().requires_grad_()
        ref_shared_l1 = shared_l1.clone().requires_grad_()
        ref_shared_l2 = shared_l2.clone().requires_grad_()
        reference = _forward_reference(
            ref_x, topk_ids, ref_scores, ref_l1, ref_l2, _TWO_RANK_CLAMP, (ref_shared_l1, ref_shared_l2)
        )
        grads = torch.autograd.grad(
            (reference * grad_y).sum(),
            [ref_x, ref_scores, ref_l1, ref_l2, ref_shared_l1, ref_shared_l2],
        )
        expected_x.append(grads[0])
        expected_scores.append(grads[1])
        expected_l1 += grads[2]
        expected_l2 += grads[3]
        expected_shared_l1.append(grads[4])
        expected_shared_l2.append(grads[5])

    for rank in range(2):
        grads = torch.load(f"{result_prefix}.{rank}.pt")
        local = slice(rank * _EXPERTS_PER_RANK, (rank + 1) * _EXPERTS_PER_RANK)
        torch.testing.assert_close(grads["x"], expected_x[rank])
        torch.testing.assert_close(grads["scores"], expected_scores[rank], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(grads["l1"], expected_l1[local])
        torch.testing.assert_close(grads["l2"], expected_l2[local])
        torch.testing.assert_close(grads["shared_l1"], expected_shared_l1[rank])
        torch.testing.assert_close(grads["shared_l2"], expected_shared_l2[rank])
        if zero_recv and rank == 1:
            # No routes reach rank 1's experts: its routed weight gradients are
            # bit-exact zeros even though its tokens still get dX back.
            assert torch.equal(grads["l1"], torch.zeros_like(grads["l1"]))
            assert torch.equal(grads["l2"], torch.zeros_like(grads["l2"]))
