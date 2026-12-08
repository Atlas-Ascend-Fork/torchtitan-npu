# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 transport for the NPU Standard AllToAll dispatcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torchao_npu.ops.mxfp8_all_to_all import mxfp8_all_to_all, mxfp8_all_to_all_quantized
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
from torchtitan.distributed.spmd_types import spmd_mesh_group

from .token_dispatcher import _resolve_mxfp8_dispatcher_factory

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig


def _resolve_ep_group(pg: str) -> ProcessGroup:
    group = spmd_mesh_group(pg)
    if group is None:
        raise RuntimeError(f"MXFP8 all-to-all requires an active process group for mesh axis {pg!r}")
    return group


def _inverse_permutation(indices: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(indices.numel(), device=indices.device)
    return torch.empty_like(positions).scatter_(0, indices, positions)


def _select_rows(activation, indices):
    if isinstance(activation, MXTensor):
        # Gather data and scales through byte views with the same row map.
        qdata = activation.qdata.view(torch.uint8).index_select(0, indices).view(activation.qdata.dtype)
        scale = activation.scale.view(torch.uint8).index_select(0, indices)
        return MXTensor(
            qdata, scale, activation.dtype, -1, activation.quant_config, requires_grad=activation.requires_grad
        )
    return activation.index_select(0, indices)


class _MXFP8ReRouting(torch.autograd.Function):
    """Keep the fused expert-major order for the activation and router scores."""

    @staticmethod
    def forward(ctx, activation, counts, scores, reroute):  # pyrefly: ignore [bad-override]
        if (
            not isinstance(activation, MXTensor)
            or activation.quant_axis != activation.ndim - 1
            or activation.qdata.dtype != torch.float8_e4m3fn
        ):
            raise ValueError("MXFP8 expert rerouting requires a last-axis float8_e4m3fn MXTensor")
        ctx.set_materialize_grads(False)
        if activation.shape[0] == 0:
            restore_indices = counts.new_empty((0,), dtype=torch.int32)
            expert_counts = counts.sum(dim=0)
            routed, routed_scores = activation, scores
        else:
            qdata, routed_scores, restore_indices, expert_counts = reroute(
                activation.qdata.view(torch.int8), counts, scores
            )
            order = _inverse_permutation(restore_indices.to(torch.long))
            scale = activation.scale.view(torch.uint8).index_select(0, order)
            routed = MXTensor(
                qdata.view(activation.qdata.dtype),
                scale,
                activation.dtype,
                -1,
                activation.quant_config,
                requires_grad=activation.requires_grad,
            )
            if scores is None:
                routed_scores = None
        ctx.save_for_backward(restore_indices)
        ctx.mark_non_differentiable(restore_indices, expert_counts)
        return routed, routed_scores, restore_indices, expert_counts

    @staticmethod
    def backward(ctx, grad_routed, grad_scores, _grad_indices, _grad_counts):  # pyrefly: ignore [bad-override]
        (restore_indices,) = ctx.saved_tensors
        indices = restore_indices.to(torch.long)
        grad_activation = _select_rows(grad_routed, indices) if grad_routed is not None else None
        grad_input_scores = grad_scores.index_select(0, indices) if grad_scores is not None else None
        return grad_activation, None, grad_input_scores, None


class _RestoreRankOrder(torch.autograd.Function):
    """Unpermute expert outputs and keep the inverse VJP in its wire representation."""

    @staticmethod
    def forward(ctx, activation, restore_indices):  # pyrefly: ignore [bad-override]
        indices = restore_indices.to(torch.long)
        ctx.save_for_backward(indices)
        return _select_rows(activation, indices)

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        (indices,) = ctx.saved_tensors
        return _select_rows(grad_output, _inverse_permutation(indices)), None


_mxfp8_alltoall_dispatchers: dict[type, type] = {}


def _get_mxfp8_alltoall_dispatcher_cls(parent_cls):
    if parent_cls in _mxfp8_alltoall_dispatchers:
        return _mxfp8_alltoall_dispatchers[parent_cls]
    parent_config_cls = parent_cls.Config

    class MXFP8AllToAllTokenDispatcher(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[valid-type, misc]
            _activation_quant_config: MXQuantizeConfig

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            activation_config = config._activation_quant_config
            if activation_config.scale_alg is None:
                raise ValueError("MXFP8 all-to-all requires a resolved activation scale algorithm")
            self.quant_params = (
                activation_config.block_size,
                activation_config.round_mode,
                activation_config.scale_alg,
                activation_config.dst_type_max,
            )

        def dispatch_activation_exchange(self, routed_input, pg, output_splits, input_splits):
            return mxfp8_all_to_all_quantized(
                routed_input,
                output_splits,
                input_splits,
                group=_resolve_ep_group(pg),
                quant_params=self.quant_params,
            )

        def reroute_activation(self, routed_input, counts, scores):
            return _MXFP8ReRouting.apply(routed_input, counts, scores, super().reroute_activation)

        def combine_activation_exchange(self, routed_output, restore_indices, pg, input_splits, output_splits):
            rank_major = _RestoreRankOrder.apply(routed_output, restore_indices)
            return mxfp8_all_to_all(
                rank_major,
                input_splits,
                output_splits,
                group=_resolve_ep_group(pg),
                quant_params=self.quant_params,
            )

    MXFP8AllToAllTokenDispatcher.__name__ = f"MXFP8{parent_cls.__name__}"
    MXFP8AllToAllTokenDispatcher.__qualname__ = f"MXFP8{parent_cls.__qualname__}"
    _mxfp8_alltoall_dispatchers[parent_cls] = MXFP8AllToAllTokenDispatcher
    _mxfp8_alltoall_dispatchers[MXFP8AllToAllTokenDispatcher] = MXFP8AllToAllTokenDispatcher
    return MXFP8AllToAllTokenDispatcher


def resolve_mxfp8_alltoall_dispatcher_factory(routed_config):
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    return _resolve_mxfp8_dispatcher_factory(
        routed_config, AllToAllTokenDispatcher, "asc", _get_mxfp8_alltoall_dispatcher_cls
    )
