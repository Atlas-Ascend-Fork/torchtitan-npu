# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Skip 0-numel FSDP2/EP shards inside TorchTitan EMA updates on Ascend NPU.

FSDP2/EP ranks can hold 0-numel local shards. PyTorch CUDA treats 0-numel
entries in ``_foreach_lerp_`` and ``_foreach_copy_`` as no-ops, whereas Ascend
rejects them in ``aclnnForeachLerpScalar`` (561103) and ``aclrtMemcpyBatchAsync``.
Narrowing this guard to ``EMA._update_group`` and ``EMA._update_offloaded``
avoids altering process-wide ``torch._foreach_*`` semantics or adding overhead
to non-EMA optimizer/FSDP2 paths.
"""

import functools
from typing import Any

import torch
import torch_npu
import torchtitan.components.optim.ema
from torchtitan.distributed.utils import get_local_tensor

_EMA_STATE_KEY = torchtitan.components.optim.ema._EMA_STATE_KEY
_original_update_group = torchtitan.components.optim.ema.EMA._update_group
_original_update_offloaded = torchtitan.components.optim.ema.EMA._update_offloaded


@functools.wraps(_original_update_group)
def _patched_update_group(
    self: Any,
    ema_opt: Any,
    tensors: list[torch.Tensor],
    decays: list[float],
) -> None:
    # Filter 0-numel shards only when every tensor is tracked; otherwise pass
    # through unfiltered so upstream raises RuntimeError uniformly across modes
    # and ranks (including ranks whose local shard for an untracked tensor is empty).
    if not self.offload_to_cpu and all(_EMA_STATE_KEY in ema_opt.state.get(t, {}) for t in tensors):
        tensors = [t for t in tensors if get_local_tensor(t).numel() > 0]
    if tensors:
        _original_update_group(self, ema_opt, tensors, decays)


@functools.wraps(_original_update_offloaded)
def _patched_update_offloaded(
    self: Any,
    params: list[torch.Tensor],
    ema_params: list[torch.Tensor],
    decay: float,
) -> None:
    filtered = [(p, e) for p, e in zip(params, ema_params, strict=True) if p.numel() > 0]
    if filtered:
        non_empty_p, non_empty_e = zip(*filtered, strict=True)
        _original_update_offloaded(self, list(non_empty_p), list(non_empty_e), decay)


def apply() -> None:
    if not torch_npu.npu.is_available():
        return
    torchtitan.components.optim.ema.EMA._update_group = _patched_update_group
    torchtitan.components.optim.ema.EMA._update_offloaded = _patched_update_offloaded


apply()
