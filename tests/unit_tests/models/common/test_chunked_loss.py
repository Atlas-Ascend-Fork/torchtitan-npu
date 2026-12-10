# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from torchtitan.components.loss import CrossEntropyLoss

from torchtitan_npu.models.common.chunked_loss import FP32HeadGradChunkedLoss


@pytest.mark.parametrize("num_chunks", [2, 4])
def test_chunked_fsdp_head_accumulates_bf16_gradients_in_fp32(tmp_path, num_chunks):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        head = nn.Linear(4, 8, bias=False)
        weight = torch.linspace(-0.5, 0.5, head.weight.numel()).reshape_as(head.weight)
        with torch.no_grad():
            head.weight.copy_(weight)
        fully_shard(
            head, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        )
        pred = torch.linspace(-1, 1, 32).reshape(8, 4).to(torch.bfloat16).requires_grad_()
        labels = torch.tensor([0, 5, 2, 3, 7, 4, 5, 1])
        count = torch.tensor(labels.numel())
        with torch.no_grad():
            head(pred)
        group = head._get_fsdp_state()._fsdp_param_groups[0]
        if not hasattr(group, "_fsdp_params_with_wider_grad_dtype"):
            pytest.skip("FSDP runtime uses its own head gradient accumulation")
        param = group.fsdp_params[0]
        loss_fn = FP32HeadGradChunkedLoss.Config(
            num_chunks=num_chunks, loss_fn=CrossEntropyLoss.Config(global_vocab_size=8)
        ).build()
        loss_fn.set_lm_head(head)
        grad_dtypes = []
        handle = head.register_forward_hook(lambda *_: grad_dtypes.append(param.unsharded_param.grad_dtype))
        try:
            loss, _ = loss_fn(pred, labels, count)
            loss.backward()
        finally:
            handle.remove()

        expected_loss = torch.zeros(())
        expected_grads = []
        expected_input_grads = []
        for inputs, targets in zip(pred.detach().chunk(num_chunks), labels.chunk(num_chunks), strict=True):
            inputs.requires_grad_()
            ref_weight = weight.bfloat16().requires_grad_()
            logits = F.linear(inputs, ref_weight).float()
            chunk_loss = F.cross_entropy(logits, targets, reduction="sum") / count
            input_grad, weight_grad = torch.autograd.grad(chunk_loss, (inputs, ref_weight))
            expected_loss += chunk_loss.detach()
            expected_grads.append(weight_grad.float())
            expected_input_grads.append(input_grad)

        assert grad_dtypes == [None] * num_chunks
        assert param.unsharded_param.grad_dtype is torch.float32
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(pred.grad, torch.cat(expected_input_grads), rtol=0, atol=0)
        torch.testing.assert_close(head.weight.grad.to_local(), sum(expected_grads), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_chunked_fsdp_head_falls_back_for_multi_output_pred(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        head = nn.Linear(4, 8, bias=False)
        fully_shard(
            head, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        )
        pred_main = torch.linspace(-1, 1, 32).reshape(8, 4).to(torch.bfloat16).requires_grad_()
        pred_mtp = torch.linspace(-0.5, 0.5, 32).reshape(8, 4).to(torch.bfloat16).requires_grad_()
        labels_main = torch.tensor([0, 5, 2, 3, 7, 4, 5, 1])
        labels_mtp = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0])
        count = torch.tensor(labels_main.numel())
        with torch.no_grad():
            head(pred_main)
        group = head._get_fsdp_state()._fsdp_param_groups[0]
        if not hasattr(group, "_fsdp_params_with_wider_grad_dtype"):
            pytest.skip("FSDP runtime uses its own head gradient accumulation")
        param = group.fsdp_params[0]
        loss_fn = FP32HeadGradChunkedLoss.Config(
            num_chunks=2, loss_fn=CrossEntropyLoss.Config(global_vocab_size=8)
        ).build()
        loss_fn.loss_fn = lambda logits, targets, token_count: (
            sum(
                F.cross_entropy(logit.float(), target, reduction="sum") / token_count
                for logit, target in zip(logits, targets, strict=True)
            ),
            {},
        )
        loss_fn.set_lm_head(head)
        grad_dtypes = []
        handle = head.register_forward_hook(lambda *_: grad_dtypes.append(param.unsharded_param.grad_dtype))
        try:
            loss, _ = loss_fn((pred_main, pred_mtp), (labels_main, labels_mtp), count)
            loss.backward()
        finally:
            handle.remove()

        assert grad_dtypes == [torch.float32] * 4
        assert param.unsharded_param.grad_dtype is torch.float32
    finally:
        dist.destroy_process_group()
