# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: pending

"""Forward explicit FSDP extension kwargs through ``Decoder._apply_fsdp``.

TorchTitan 0.4.0's decoder wrapper has no way to pass the
``ignored_params`` / ``param_dtype_override_fn`` that models with sparse or
FP32-pinned parameters need. Keep the released implementation and add the
two keyword-only, default-``None`` parameters so a model that owns such
parameters can pass them explicitly. Remove this patch when the pinned
version carries the upstream extension point.
"""

import torchtitan.models.common.decoder as _decoder
from torchtitan.config import TORCH_DTYPE_MAP


def _apply_fsdp(
    self,
    *,
    parallelism_context,
    training,
    parallelism,
    ignored_params=None,
    param_dtype_override_fn=None,
) -> None:
    from torchtitan.distributed.fsdp import (
        resolve_fsdp_mesh,
        resolve_sparse_fsdp_mesh,
    )

    if ignored_params is None and param_dtype_override_fn is None:
        from torchtitan.distributed.fsdp import apply_fsdp_to_decoder
    else:
        from torchtitan_npu.extensions.torchtitan.distributed.fsdp import (
            apply_fsdp_to_decoder,
        )

    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
    edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
    apply_fsdp_to_decoder(
        self,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        pp_enabled=parallelism_context.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        ep_degree=parallelism_context.ep,
        edp_mesh=edp_mesh,
        dp_mesh_dims=dp_mesh_dims,
        edp_mesh_dims=edp_mesh_dims,
        symm_mem_scope=parallelism.fsdp_symm_mem_scope,
        ignored_params=ignored_params,
        param_dtype_override_fn=param_dtype_override_fn,
    )


_decoder.Decoder._apply_fsdp = _apply_fsdp
