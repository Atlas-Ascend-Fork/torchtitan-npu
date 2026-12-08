# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: pending

"""Let ``MultimodalModel._apply_fsdp`` pass FSDP extension kwargs through.

The released mixin wraps the encoders and then delegates to the decoder
wrapper. Add the same two keyword-only, default-``None`` parameters as the
decoder patch so a multimodal subclass can hand its ``ignored_params`` /
``param_dtype_override_fn`` to the decoder unit without a model attribute
lookup. Remove this patch with the upstream extension point.
"""

import torchtitan.models.common.multimodal as _multimodal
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
        apply_fsdp_to_multimodal_encoder,
        resolve_fsdp_mesh,
    )

    # Encoders are CP-invariant, so FSDP shards them over dp_shard only.
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(
        parallelism_context, shard_on_cp_axis=False
    )
    for encoder_fqn in self.multimodal_encoder_fqns:
        encoder = getattr(self, encoder_fqn)
        if encoder is not None:
            apply_fsdp_to_multimodal_encoder(
                encoder,
                dp_mesh,
                param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
                reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
                reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
                pp_enabled=parallelism_context.pp_enabled,
                cpu_offload=training.enable_cpu_offload,
                dp_mesh_dims=dp_mesh_dims,
            )
    super(_multimodal.MultimodalModel, self)._apply_fsdp(
        parallelism_context=parallelism_context,
        training=training,
        parallelism=parallelism,
        ignored_params=ignored_params,
        param_dtype_override_fn=param_dtype_override_fn,
    )


_multimodal.MultimodalModel._apply_fsdp = _apply_fsdp
