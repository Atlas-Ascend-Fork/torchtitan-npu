# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FSDP mixed-precision gradient accumulation for chunked output heads."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torchtitan.components.loss import ChunkedLossWrapper

if TYPE_CHECKING:
    from torch.utils.hooks import RemovableHandle


class FP32HeadGradChunkedLoss(ChunkedLossWrapper):
    """Accumulate BF16 head gradients in FP32 outside the autograd leaf."""

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        pass

    def __call__(
        self,
        pred: torch.Tensor | tuple[torch.Tensor, ...],
        labels: torch.Tensor | tuple[torch.Tensor, ...],
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        head = self.lm_head
        if (
            not isinstance(head, FSDPModule)
            # Multi-output (e.g. MTP) invokes lm_head multiple times inside one
            # chunk; clearing leaf.grad_dtype would accumulate those intra-chunk
            # gradients in BF16 before the post-accumulate hook widens them.
            or not isinstance(pred, torch.Tensor)
            or self.num_chunks < 2
            or not torch.is_grad_enabled()
            or getattr(head, "inplace_wgrad_accum", False)
        ):
            return super().__call__(pred, labels, global_loss_token_counts, **loss_inputs)

        # The pinned FSDP runtime populates _fsdp_param_groups and
        # _fsdp_params_with_wider_grad_dtype on lazy init, so the very first
        # microbatch falls back to super().__call__ before this path activates.
        # Runtimes with a separate FSDP accumulation buffer also stay on super().
        groups = getattr(head._get_fsdp_state(), "_fsdp_param_groups", ())
        for group in groups:
            for param in getattr(group, "_fsdp_params_with_wider_grad_dtype", ()):
                if (
                    param._module_info.module is head
                    and param._module_info.param_name == "weight"
                    and not param._module_info.shared_modules
                    and param.sharded_param.requires_grad
                    and param.param_dtype == torch.bfloat16
                    and param.reduce_dtype == torch.float32
                ):
                    return self._call_with_fp32_head_grad(
                        head, group, param, pred, labels, global_loss_token_counts, **loss_inputs
                    )
        return super().__call__(pred, labels, global_loss_token_counts, **loss_inputs)

    def _call_with_fp32_head_grad(
        self, head: nn.Module, group, param, pred, labels, global_loss_token_counts, **loss_inputs
    ):
        accumulator: torch.Tensor | None = None
        leaf: nn.Parameter | None = None
        orig_grad_dtype: torch.dtype | None = None
        grad_hook: RemovableHandle | None = None

        def accumulate(weight):
            nonlocal accumulator
            grad = weight.grad
            if accumulator is None:
                if group.reduce_grads:
                    return
                accumulator = grad.to(torch.float32)
            else:
                accumulator.add_(grad)
            weight.grad = None
            if group.reduce_grads:
                # Hand the FP32 gradient to the native final-chunk ReduceScatter.
                weight.grad_dtype = orig_grad_dtype
                weight.grad = accumulator
                accumulator = None

        def prepare_head_grad(_module, _args):
            nonlocal leaf, orig_grad_dtype, grad_hook
            if leaf is None:
                leaf = param.unsharded_param
                orig_grad_dtype = leaf.grad_dtype
                if leaf.grad is None:
                    grad_hook = leaf.register_post_accumulate_grad_hook(accumulate)
            # The FSDP forward pre-hook has already unsharded the head. Each
            # chunk can produce a BF16 gradient before the hook widens it.
            if grad_hook is not None:
                leaf.grad_dtype = None

        forward_hook = head.register_forward_pre_hook(prepare_head_grad)
        try:
            result = super().__call__(pred, labels, global_loss_token_counts, **loss_inputs)
            if accumulator is not None:
                raise RuntimeError("FSDP chunked loss did not reduce the accumulated head gradient")
            return result
        finally:
            forward_hook.remove()
            if grad_hook is not None and leaf is not None:
                grad_hook.remove()
                leaf.grad_dtype = orig_grad_dtype
