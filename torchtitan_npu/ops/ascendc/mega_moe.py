# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MegaMoE (A16W16) custom op with an analytic backward."""

__all__ = [
    "MegaMoeSymmBufferHandle",
    "destroy_mega_moe_context",
    "get_mega_moe_context",
    "init_mega_moe_context",
    "mega_moe_context_initialized",
]

from dataclasses import dataclass
from typing import Any

import cann_ops_transformer.ops.mc2.mega_moe as _vendor_mega_moe
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from torch import _grouped_mm
from torch._library.opaque_object import (
    CustomClassBase,  # pyrefly: ignore [missing-module-attribute]
    MemberType,  # pyrefly: ignore [missing-module-attribute]
    register_custom_class,  # pyrefly: ignore [missing-module-attribute]
)
from torch.distributed._functional_collectives import all_to_all_single as _functional_all_to_all_single

from .moe_re_routing import npu_moe_re_routing
from .moe_token_unpermute import npu_moe_token_unpermute


@dataclass(kw_only=True, eq=False)
class MegaMoeSymmBufferHandle(CustomClassBase):
    """Opaque transport for the vendor ``SymmBuffer``, the source EP group and the dedicated group."""

    sym_buffer: Any
    ep_group: Any
    mega_group: Any

    def __post_init__(self) -> None:
        missing = [name for name in ("sym_buffer", "ep_group", "mega_group") if getattr(self, name) is None]
        if missing:
            raise ValueError(f"MegaMoeSymmBufferHandle is missing required fields: {', '.join(missing)}.")

    def __eq__(self, other):
        return (
            isinstance(other, MegaMoeSymmBufferHandle)
            and self.sym_buffer is other.sym_buffer
            and self.ep_group is other.ep_group
            and self.mega_group is other.mega_group
        )

    def __hash__(self):
        return hash((id(self.sym_buffer), id(self.ep_group), id(self.mega_group)))


# The backward reads ``ep_group``; ``USE_REAL`` keeps the live ProcessGroup on
# the handle (a process-wide singleton, so it never changes).
register_custom_class(
    MegaMoeSymmBufferHandle,
    typ="symbolic",
    members={
        "ep_group": MemberType.USE_REAL,
        "mega_group": MemberType.USE_REAL,
    },
)


_CONTEXT: MegaMoeSymmBufferHandle | None = None

# ``None`` until a probe succeeds. A failed probe must not be cached: early
# calls may run before device selection, and the platform cannot change later.
_KFC_PLATFORM: bool | None = None


def _detect_kfc_platform() -> bool:
    """Whether the device uses the MegaMoE KFC backend (``Ascend910*``); ``False`` on a host without a device.

    The platform does not change during a run, so a successful probe is cached:
    the forward queries it on every fused op call. A probe that fails because
    no device is ready yet returns ``False`` without caching, so a later call
    after device selection still detects the real platform.
    """
    global _KFC_PLATFORM
    if _KFC_PLATFORM is None:
        try:
            _KFC_PLATFORM = "Ascend910" in torch_npu.npu.get_device_name()
        except (AttributeError, TypeError, RuntimeError):
            return False
    return _KFC_PLATFORM


def _hccl_buffer_size_mb(
    *,
    ep_world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    max_recv_token_num: int,
) -> int:
    """Required CCL window in megabytes for the A16W16 path."""
    from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import _get_mega_moe_ccl_buffer_size

    required_mb = _get_mega_moe_ccl_buffer_size(
        ep_world_size=ep_world_size,
        moe_expert_num=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        max_recv_token_num=max_recv_token_num,
        dispatch_quant_mode=0,
        dispatch_quant_out_dtype=None,
        combine_quant_mode=0,
        comm_alg="",
        combine_comm_mode=0,
        topk_weights_type=0,
        server_num=0,
    )
    return max(int(required_mb), 1)


def init_mega_moe_context(
    ep_group,
    *,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    max_recv_token_num: int = 0,
) -> MegaMoeSymmBufferHandle:
    """Create the process-wide handle: dedicated HCCL group, ``SymmBuffer`` and ``ep_group``.

    The vendor allows a single ``get_symm_buffer_for_mega_moe`` call per process,
    so a second call raises; use :func:`get_mega_moe_context` afterwards and
    :func:`destroy_mega_moe_context` to release it.
    """
    global _CONTEXT

    # ``None`` would silently resolve to the world group below.
    if ep_group is None:
        raise ValueError("init_mega_moe_context requires an EP process group; got None.")

    if not dist.is_initialized():
        raise RuntimeError("init_mega_moe_context requires torch.distributed to be initialized")

    if _CONTEXT is not None:
        raise RuntimeError(
            "npu_mega_moe context is already initialized in this process; "
            "call get_mega_moe_context() instead of init_mega_moe_context()"
        )

    # Warm the EP communicator so the first backward does not initialize HCCL
    # inside the autograd engine. Done before any MegaMoE resource exists, so a
    # failure here leaves nothing half-built.
    ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank(ep_group))

    ranks = tuple(dist.get_process_group_ranks(ep_group))
    # The fused kernel rejects EP=1 (A3 accepts {2, 4, 8, ...}; A5 requires >= 2).
    if len(ranks) < 2:
        raise ValueError(f"MegaMoE requires an EP group with at least 2 ranks, got {len(ranks)}.")
    # Every rank owns one contiguous slice of the experts; the backward splits
    # routing counts into ``(ep_size, num_local_experts)`` and would fail in a
    # deep ``view`` if the counts do not divide evenly.
    if num_experts % len(ranks) != 0:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by the EP group size ({len(ranks)}).")

    group_kwargs: dict[str, Any] = {
        "ranks": list(ranks),
        "backend": "hccl",
        "group_desc": "asc_mega_moe",
        "use_local_synchronization": True,
    }
    # A2/A3 use the KFC backend, which borrows HCCL's communicator buffer, so
    # the group needs an explicit size; other products allocate their own window.
    if _detect_kfc_platform():
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {
            "hccl_buffer_size": _hccl_buffer_size_mb(
                ep_world_size=len(ranks),
                num_experts=num_experts,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                max_recv_token_num=max_recv_token_num,
            )
        }
        group_kwargs["pg_options"] = options
    mega_group: Any = dist.new_group(**group_kwargs)
    try:
        # SymmBuffer reads the comm name with init_comm=False, so materialize it here.
        mega_group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank(mega_group))
        sym_buffer = _vendor_mega_moe.get_symm_buffer_for_mega_moe(
            mega_group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            max_recv_token_num=max_recv_token_num,
            dispatch_quant_mode=0,
            dispatch_quant_out_dtype=None,
        )
    except BaseException:
        # No buffer depends on ``mega_group`` yet; release its communicator so a
        # retry in this process can create a fresh one.
        dist.destroy_process_group(mega_group)
        raise

    _CONTEXT = MegaMoeSymmBufferHandle(sym_buffer=sym_buffer, ep_group=ep_group, mega_group=mega_group)
    return _CONTEXT


def mega_moe_context_initialized() -> bool:
    """Whether this process already created the singleton MegaMoE handle."""
    return _CONTEXT is not None


def destroy_mega_moe_context() -> None:
    """Release the process-wide handle: the vendor ``SymmBuffer`` and its dedicated HCCL group.

    Idempotent. The caller's EP group passed to :func:`init_mega_moe_context` is
    not touched. Whether the vendor allows re-initialization afterwards depends
    on it releasing its communicator context in ``SymmBuffer.destroy()``.
    """
    global _CONTEXT
    if _CONTEXT is None:
        return
    handle = _CONTEXT
    _CONTEXT = None
    try:
        handle.sym_buffer.destroy()
    finally:
        dist.destroy_process_group(handle.mega_group)


def get_mega_moe_context() -> MegaMoeSymmBufferHandle:
    """Return the handle injected at wiring time, or raise if wiring has not run."""
    if _CONTEXT is None:
        raise RuntimeError(
            "npu_mega_moe context is not initialized; call init_mega_moe_context() "
            "from the model wiring hook before the first forward"
        )
    return _CONTEXT


def _expert_weight_list(weights: torch.Tensor, name: str) -> list[torch.Tensor]:
    """Convert a 2D single-expert or 3D stacked weight tensor to the vendor's list."""
    if weights.dim() == 2:
        return [weights]
    if weights.dim() == 3:
        return [chunk.squeeze(0) for chunk in torch.tensor_split(weights, weights.size(0), dim=0)]
    raise ValueError(f"{name} must be a 2D or 3D tensor, got {weights.dim()}D")


def _validate_stock_weight_forms(
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    shared_l1_weights: torch.Tensor | None,
    shared_l2_weights: torch.Tensor | None,
) -> None:
    """Reject mixed stacked/single forms before the backward assumes one of them."""
    routed_stacked = l1_weights.dim() == 4 and l1_weights.size(1) == 2 and l2_weights.dim() == 3
    routed_single = l1_weights.dim() == 3 and l1_weights.size(0) == 2 and l2_weights.dim() == 2
    routed_form_ok = (routed_stacked and l1_weights.size(0) == l2_weights.size(0)) or routed_single
    if not routed_form_ok:
        raise ValueError(
            "Routed weights must be both stacked (E, 2, F, D)/(E, D, F) with the same E, or both "
            f"one expert (2, F, D)/(D, F); got {tuple(l1_weights.shape)} and {tuple(l2_weights.shape)}."
        )

    if shared_l1_weights is None and shared_l2_weights is None:
        return
    if shared_l1_weights is None or shared_l2_weights is None:
        raise ValueError("shared_l1_weights and shared_l2_weights must be both set or both None")

    shared_stacked = shared_l1_weights.dim() == 4 and shared_l1_weights.size(1) == 2 and shared_l2_weights.dim() == 3
    shared_single = shared_l1_weights.dim() == 3 and shared_l1_weights.size(0) == 2 and shared_l2_weights.dim() == 2
    shared_form_ok = (shared_stacked and shared_l1_weights.size(0) == shared_l2_weights.size(0)) or shared_single
    if not shared_form_ok:
        raise ValueError(
            "Shared weights must be both one expert (2, F, D)/(D, F) or both stacked "
            f"(S, 2, F, D)/(S, D, F) with the same S; got {tuple(shared_l1_weights.shape)} and "
            f"{tuple(shared_l2_weights.shape)}."
        )


@torch.library.custom_op("torchtitan_npu::npu_mega_moe", mutates_args=())
def _npu_mega_moe_impl(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    sym_buffer: MegaMoeSymmBufferHandle,
    shared_l1_weights: torch.Tensor | None,
    shared_l2_weights: torch.Tensor | None,
    activation: str | None,
    activation_clamp: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward of ``torchtitan_npu::npu_mega_moe``.

    Weights use the stock model storage. Routed weights are either the stacked
    ``l1 (E, 2, F, D)`` / ``l2 (E, D, F)`` or one expert ``l1 (2, F, D)`` /
    ``l2 (D, F)``; shared weights are either ``l1 (2, F, D)`` / ``l2 (D, F)`` or
    stacked ``l1 (S, 2, F, D)`` / ``l2 (S, D, F)`` (``Linear`` stores
    ``(out, in)``). A2/A3 build the contiguous vendor ``(..., in, out)`` copies
    here, once per forward; other platforms consume the stock orientation
    directly. The saved tensors are the stock weights, so the backward does not
    retain duplicated weights.
    """
    # ``None`` selects the default: ``"swiglu"`` without a clamp.
    if activation is None:
        activation = "swiglu"
    if activation != "swiglu":
        raise ValueError(f"npu_mega_moe currently supports activation='swiglu' only, got {activation!r}")
    _validate_stock_weight_forms(l1_weights, l2_weights, shared_l1_weights, shared_l2_weights)
    # The gate/up projection axis flattens the same way on every platform; the
    # down weights keep their stock shape.
    l1_gate_up = l1_weights.flatten(-3, -2)
    shared_l1_gate_up = None if shared_l1_weights is None else shared_l1_weights.flatten(-3, -2)
    if _detect_kfc_platform():
        # A2/A3 take the contiguous vendor ``(..., in, out)`` orientation; other
        # platforms consume the stock orientation directly.
        l1_gate_up = l1_gate_up.transpose(-1, -2).contiguous()
        l2_weights = l2_weights.transpose(-1, -2).contiguous()
        if shared_l1_gate_up is not None:
            shared_l1_gate_up = shared_l1_gate_up.transpose(-1, -2).contiguous()
        if shared_l2_weights is not None:
            shared_l2_weights = shared_l2_weights.transpose(-1, -2).contiguous()
    return _vendor_mega_moe.mega_moe(
        x,
        topk_ids,
        topk_weights,
        _expert_weight_list(l1_gate_up, "l1_weights"),
        _expert_weight_list(l2_weights, "l2_weights"),
        sym_buffer.sym_buffer,
        activation=activation,
        activation_clamp=activation_clamp,
        shared_l1_weights=(
            None if shared_l1_gate_up is None else _expert_weight_list(shared_l1_gate_up, "shared_l1_weights")
        ),
        shared_l2_weights=(
            None if shared_l2_weights is None else _expert_weight_list(shared_l2_weights, "shared_l2_weights")
        ),
    )


@_npu_mega_moe_impl.register_fake
def _npu_mega_moe_fake(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    sym_buffer: MegaMoeSymmBufferHandle,
    shared_l1_weights: torch.Tensor | None,
    shared_l2_weights: torch.Tensor | None,
    activation: str | None,
    activation_clamp: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Meta implementation of ``torchtitan_npu::npu_mega_moe``."""
    # Only the output shapes matter here; every other input is shape-irrelevant.
    num_local_experts = l1_weights.size(0) if l1_weights.dim() == 4 else 1
    return torch.empty_like(x), x.new_empty((num_local_experts,), dtype=torch.int32)


def _npu_mega_moe_setup_context(ctx, inputs, output):
    """Save the backward inputs and the opaque handle."""
    (
        x,
        topk_ids,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        _activation,  # validated by the forward; the backward only needs the clamp
        activation_clamp,
    ) = inputs
    ctx.save_for_backward(
        x,
        topk_ids,
        topk_weights,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
    )
    ctx.handle = sym_buffer
    ctx.activation_clamp = activation_clamp
    # The routing counts are non-differentiable.
    ctx.mark_non_differentiable(output[1])


def _effective_clamp(activation_clamp: float | None) -> float:
    """SwiGLU clamp as the kernel interprets it (unset or ``0`` means none)."""
    if activation_clamp is None:
        return 0.0
    clamp = float(activation_clamp)
    return clamp if clamp > 0.0 else 0.0


def _swiglu(gate: torch.Tensor, up: torch.Tensor, clamp: float):
    """Clamped SwiGLU forward; also returns the clamp inputs for the backward."""
    if clamp > 0.0:
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
    return F.silu(gate) * up, gate, up


def _swiglu_backward(
    grad_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_clamped: torch.Tensor,
    up_clamped: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``silu(min(gate, c)) * clip(up, -c, c)`` in the input dtype."""
    sigmoid = torch.sigmoid(gate_clamped)
    # d silu(z) / dz = sigmoid(z) * (1 + z * (1 - sigmoid(z)))
    d_silu = sigmoid * (1 + gate_clamped * (1 - sigmoid))
    # The clamp is piecewise linear: keep the gradient only where it was inactive.
    grad_gate = grad_act * up_clamped * d_silu * (gate_clamped == gate)
    grad_up = grad_act * (gate_clamped * sigmoid) * (up_clamped == up)
    return grad_gate, grad_up


def _linear_backward(
    activation: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``output = activation @ weight.T`` for a stock ``(out, in)`` weight."""
    return grad_output @ weight, grad_output.transpose(-2, -1) @ activation


def _batched_linear_backward(
    activation: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched :func:`_linear_backward` over 3-D ``(S, ...)`` stacks."""
    return torch.bmm(grad_output, weight), torch.bmm(grad_output.transpose(-2, -1), activation)


def _shared_expert_grads(
    x: torch.Tensor,
    grad_y: torch.Tensor,
    shared_l1_weights: torch.Tensor,
    shared_l2_weights: torch.Tensor,
    clamp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local shared-expert gradients from the stock layouts; no communication.

    ``shared_l1_weights`` is ``(2, F, D)`` or stacked ``(S, 2, F, D)`` and
    ``shared_l2_weights`` is ``(D, F)`` or ``(S, D, F)`` (``Linear.w2`` stores
    ``(out, in)``). A single shared expert keeps the plain 2-D path (``mm``, no
    batch axis); stacked shared experts run every expert and sum their outputs
    and keep the same layout.
    """
    if shared_l1_weights.dim() == 3:
        # One shared expert keeps the plain 2-D path: no batch axis, plain mm.
        l1_gate_up = shared_l1_weights.flatten(0, 1)
        gate, up = torch.tensor_split(x @ l1_gate_up.transpose(-1, -2), 2, dim=-1)
        act, gate_clamped, up_clamped = _swiglu(gate, up, clamp)
        grad_act, grad_l2 = _linear_backward(act, shared_l2_weights, grad_y)
        grad_gate, grad_up = _swiglu_backward(grad_act, gate, up, gate_clamped, up_clamped)
        grad_gate_up = torch.cat((grad_gate, grad_up), dim=-1)
        grad_x, grad_l1 = _linear_backward(x, l1_gate_up, grad_gate_up)
    else:
        num_shared_experts = shared_l1_weights.shape[0]
        l1_gate_up = shared_l1_weights.flatten(1, 2)
        x_batched = x.unsqueeze(0).expand(num_shared_experts, -1, -1)
        grad_y_batched = grad_y.unsqueeze(0).expand(num_shared_experts, -1, -1)
        gate, up = torch.tensor_split(torch.bmm(x_batched, l1_gate_up.transpose(-1, -2)), 2, dim=-1)
        act, gate_clamped, up_clamped = _swiglu(gate, up, clamp)
        grad_act, grad_l2 = _batched_linear_backward(act, shared_l2_weights, grad_y_batched)
        grad_gate, grad_up = _swiglu_backward(grad_act, gate, up, gate_clamped, up_clamped)
        grad_gate_up = torch.cat((grad_gate, grad_up), dim=-1)
        grad_x, grad_l1 = _batched_linear_backward(x_batched, l1_gate_up, grad_gate_up)
        grad_x = grad_x.sum(dim=0)
    return grad_l1.view(shared_l1_weights.shape), grad_l2, grad_x


def _wait(tensor: torch.Tensor) -> torch.Tensor:
    """Wait on a launched collective at first use; identity for a materialized tensor."""
    return torch.ops._c10d_functional.wait_tensor(tensor)


def _mega_moe_backward_impl(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    grad_y: torch.Tensor,
    *,
    ep_group,
    activation_clamp: float | None,
    shared_l1_weights: torch.Tensor | None,
    shared_l2_weights: torch.Tensor | None,
):
    """Analytic backward of ``torchtitan_npu::npu_mega_moe`` (A16W16, SwiGLU).

    Recomputes the expert FFN and mirrors ``AscAllToAllTokenDispatcher``'s
    permute / variable-split all-to-all / re-routing kernels. Collectives are
    launched unwaited and waited on where their payload is first consumed, so
    the local compute overlaps the transfers; the routing counts are the only
    mandatory host sync.

    ``_vendor_mega_moe`` does not pad or align its forward exchanges, so this
    replay dispatches the exact routing counts and matches the forward row for
    row.

    The EP group is required and must have at least two ranks (the vendor
    rejects EP=1). Shared-expert gradients cover only this rank's tokens and
    rely on the caller's data-parallel reduction.
    """
    clamp = _effective_clamp(activation_clamp)
    num_tokens, top_k = topk_weights.shape
    ep_size = dist.get_world_size(ep_group)

    # The forward's form validation already guarantees mutually consistent routed forms.
    routed_unstacked = l1_weights.dim() == 3
    if routed_unstacked:
        l1_weights = l1_weights.unsqueeze(0)
        l2_weights = l2_weights.unsqueeze(0)
    num_local_experts = l1_weights.shape[0]
    # Stock ``(E, 2, F, D)`` flattened to the contiguous ``(E, 2F, D)``.
    l1_gate_up = l1_weights.flatten(-3, -2)

    # -- Stage 1: launch the routing-count exchange -----------------------
    # One row per destination rank: this rank's route counts for that rank's experts.
    counts_per_rank = torch.bincount(
        topk_ids.reshape(-1),
        minlength=ep_size * num_local_experts,
    ).view(ep_size, num_local_experts)
    counts_recv = _functional_all_to_all_single(
        counts_per_rank,
        output_split_sizes=[1] * ep_size,
        input_split_sizes=[1] * ep_size,
        group=ep_group,
    )

    # -- Stage 2: permute x while the count exchange drains ---------------
    routed_x, sorted_indices = torch_npu.npu_moe_token_permute(x, topk_ids)

    recv_counts = _wait(counts_recv)
    del counts_recv
    # The only host sync: this rank's send counts and the received counts
    # come back in one D2H copy.
    splits = torch.cat((counts_per_rank.sum(dim=1), recv_counts.sum(dim=1))).tolist()
    send_splits, recv_splits = splits[:ep_size], splits[ep_size:]
    del counts_per_rank

    # -- Stage 3: launch the three payload exchanges ----------------------
    # The launch order is x, weights, dY on every rank; x goes first so the
    # other permutations run while its transfer drains.
    recv_x = _functional_all_to_all_single(
        routed_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
    )

    routed_weights = torch_npu.npu_moe_token_permute(
        topk_weights.reshape(-1, 1),
        topk_ids.reshape(-1, 1),
    )[0].reshape(-1)
    recv_weights = _functional_all_to_all_single(
        routed_weights, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
    )

    routed_dy, _ = torch_npu.npu_moe_token_permute(grad_y, topk_ids)
    recv_dy = _functional_all_to_all_single(
        routed_dy, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
    )

    # TODO: chunk each payload by destination rank if peak memory matters.

    # -- Stage 4: shared experts (no communication) overlap the exchanges -
    if shared_l1_weights is not None and shared_l2_weights is not None:
        grad_shared_l1, grad_shared_l2, grad_shared_x = _shared_expert_grads(
            x, grad_y, shared_l1_weights, shared_l2_weights, clamp
        )
    else:
        grad_shared_l1 = grad_shared_l2 = grad_shared_x = None

    # -- Stage 5: regroup x and recompute gate/up + SwiGLU ----------------
    # The offsets follow from the received counts, not the payload; they stay
    # small enough for int32 ``offs``.
    expert_offsets = recv_counts.sum(0).cumsum(0, dtype=torch.int32)
    recv_x = _wait(recv_x)
    del routed_x  # the x transfer has completed
    x_expert, _, restore_indices, _ = npu_moe_re_routing(recv_x, recv_counts)
    del recv_x

    gate_up = _grouped_mm(x_expert, l1_gate_up.transpose(-1, -2), offs=expert_offsets)
    gate, up = torch.tensor_split(gate_up, 2, dim=-1)
    del gate_up
    act, gate_clamped, up_clamped = _swiglu(gate, up, clamp)

    # -- Stage 6: dY lands; its reroute also permutes the combine weights -
    recv_dy = _wait(recv_dy)
    del routed_dy  # the dY transfer has completed
    # ``per_token_scales`` follows the same rank-major -> expert-major
    # permutation, so the routing weights need no separate scatter. The
    # re-routing kernel accepts only fp32/e8m0 scales, so half-precision scores
    # are upcast (exact) before the call.
    recv_scales = _wait(recv_weights)
    if recv_scales.dtype in (torch.bfloat16, torch.float16):
        recv_scales = recv_scales.float()
    grad_expert, route_weights, _, _ = npu_moe_re_routing(recv_dy, recv_counts, per_token_scales=recv_scales)
    # ``route_weights`` stays in the (fp32) scales dtype: consumers cast it to
    # the activation dtype or round once into an activation-dtype buffer.
    del recv_dy, recv_counts, recv_weights, routed_weights, recv_scales

    # -- Stage 7: expert backward, first GEMM -----------------------------
    # The router score is absorbed before the down projection, as in the stock
    # path: ``dL/dh`` is computed unscaled, the combine-weight gradient is its
    # row dot with ``act``, and the SwiGLU gradient sees ``w * dL/dh``.
    grad_h = _grouped_mm(grad_expert, l2_weights, offs=expert_offsets)

    # -- Stage 8: launch the dweights return ------------------------------
    # Only the combine-weight gradient is needed, so the exchange is in flight
    # while the expert backward below runs.
    # Combine-weight gradient: bf16 products, fp32 accumulation, so neither
    # operand is upcast by hand.
    grad_route_weights = (grad_h * act).sum(dim=-1, dtype=torch.float32)
    routed_grad_weights = npu_moe_token_unpermute(grad_route_weights.reshape(-1, 1), restore_indices, None).reshape(-1)
    recv_grad_weights = _functional_all_to_all_single(
        routed_grad_weights, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
    )

    # -- Stage 9: expert backward on the dX critical path -----------------
    # The scaled gradients only feed bf16 GEMMs, so scale in their own dtype.
    route_scale = route_weights.unsqueeze(-1).to(grad_h.dtype)
    grad_act = grad_h * route_scale
    del grad_h, route_scale
    grad_gate, grad_up = _swiglu_backward(grad_act, gate, up, gate_clamped, up_clamped)
    grad_gate_up = torch.cat((grad_gate, grad_up), dim=-1)
    # Input gradient of L1; the dX exchange consumes it.
    grad_x_expert = _grouped_mm(grad_gate_up, l1_gate_up, offs=expert_offsets)
    del gate, up, gate_clamped, up_clamped, grad_gate, grad_up, grad_act

    # -- Stage 10: launch the dX return -----------------------------------
    routed_grad_x = npu_moe_token_unpermute(grad_x_expert, restore_indices, None)
    recv_grad_x = _functional_all_to_all_single(
        routed_grad_x, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
    )
    del grad_x_expert

    # -- Stage 11: weight gradients while the returns drain ---------------
    # The score-scaled activation is only read by the ``w2`` gradient. The fp32
    # product is written straight into a bf16 buffer, so it rounds once, as in
    # the stock forward.
    score_swiglu_output = torch.empty_like(act)
    torch.mul(act, route_weights.unsqueeze(-1), out=score_swiglu_output)
    # Weight gradients directly in the stock layouts: the down projection
    # returns ``(E, D, F)``, and the gate/up gradient regroups the flat ``2F``
    # rows into the stock ``(2, F)`` projection axis.
    grad_l2 = _grouped_mm(grad_expert.transpose(-2, -1), score_swiglu_output, offs=expert_offsets)
    grad_l1 = _grouped_mm(grad_gate_up.transpose(-2, -1), x_expert, offs=expert_offsets).view(
        num_local_experts, *l1_weights.shape[1:]
    )
    del x_expert, act, score_swiglu_output, grad_expert, grad_gate_up, route_weights

    # -- Stage 12: combine the returned gradients -------------------------
    grad_x = npu_moe_token_unpermute(_wait(recv_grad_x), sorted_indices, torch.ones_like(topk_weights))
    del routed_grad_x, recv_grad_x  # the dX transfer has completed
    # The combine-weight gradient is accumulated in fp32; return it in the input
    # dtype like every other gradient.
    grad_topk_weights = (
        npu_moe_token_unpermute(
            _wait(recv_grad_weights).reshape(-1, 1),
            sorted_indices,
            None,
        )
        .reshape(num_tokens, top_k)
        .to(topk_weights.dtype)
    )
    del routed_grad_weights, recv_grad_weights

    if grad_shared_x is not None:
        grad_x = grad_x + grad_shared_x

    if routed_unstacked:
        grad_l1 = grad_l1.squeeze(0)
        grad_l2 = grad_l2.squeeze(0)

    return (
        grad_x,
        None,  # topk_ids
        grad_topk_weights,
        grad_l1,
        grad_l2,
        None,  # sym_buffer handle
        grad_shared_l1,
        grad_shared_l2,
        None,  # activation (str, non-tensor)
        None,  # activation_clamp (float, non-tensor)
    )


def _npu_mega_moe_backward(ctx, grad_y, grad_expert_token_nums):
    """Backward of ``torchtitan_npu::npu_mega_moe``."""
    # The routing counts are non-differentiable metadata.
    del grad_expert_token_nums
    if grad_y is None:
        # No gradient for the output: propagate none for every input.
        return (None,) * 10

    (
        x,
        topk_ids,
        topk_weights,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
    ) = ctx.saved_tensors

    return _mega_moe_backward_impl(
        x,
        topk_ids,
        topk_weights,
        l1_weights,
        l2_weights,
        grad_y,
        ep_group=ctx.handle.ep_group,
        activation_clamp=ctx.activation_clamp,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
    )


_npu_mega_moe_impl.register_autograd(_npu_mega_moe_backward, setup_context=_npu_mega_moe_setup_context)
