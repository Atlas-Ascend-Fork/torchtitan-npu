# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: pending

"""Allow extra per-token fields through the multimodal packing pipeline.

TorchTitan 0.4.0's ``MMSamplePackingConfig`` carries a fixed set of text and
media fields, so a model that needs another token-aligned tensor (modality
roles, document ids, boundary flags) has to reimplement packing. Reuse the
released first-fit packer and let a subclass declare the extra fields with the
value to pad them with. Remove this patch when the dependency accepts extra
meta features.
"""

from functools import partial
from typing import Any

import grain.python as grain
import numpy as np
import torch
import torchtitan.components.data.multimodal.mm_collator as _mm_collator
import torchtitan.components.data.multimodal.mm_datasets as _mm_datasets
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.data.multimodal.mm_datasets import MMSamplePackingConfig

_original_build = MMSamplePackingConfig.build


def _extra_fields(config: MMSamplePackingConfig) -> dict[str, Any]:
    return dict(getattr(config, "extra_meta_features", {}) or {})


def _packing_input(sample: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    converted = _mm_datasets._mm_sample_to_packing_input(sample)
    for name in extra:
        converted[name] = np.asarray(sample[name])
    return converted


def _packing_output(
    packing_output: dict[str, Any],
    extra: dict[str, Any],
    *,
    max_context_length: int,
) -> dict[str, Any]:
    converted = _mm_datasets._packing_output_to_mm_sample(
        packing_output, max_context_length=max_context_length
    )
    for name in extra:
        converted[name] = torch.from_numpy(np.asarray(packing_output[name]))
    converted["packed_length"] = int(np.count_nonzero(packing_output["input_ids_segment_ids"]))
    return converted


def build(
    self,
    *,
    context,
    dataset_iteration_policy,
) -> grain.IterDataset[dict[str, Any]]:
    extra = _extra_fields(self)
    if not extra:
        return _original_build(
            self,
            context=context,
            dataset_iteration_policy=dataset_iteration_policy,
        )
    dataset = self.dataset.build(
        context=context,
        dataset_iteration_policy=dataset_iteration_policy,
    )
    dataset = dataset.filter(
        lambda sample: len(sample["input_ids"]) <= context.max_context_length
    )
    dataset = dataset.map(partial(_packing_input, extra=extra))
    if isinstance(dataset, grain.MapDataset):
        dataset = dataset.to_iter_dataset(read_options=context.read_options)
    length_struct = {
        "input_ids": context.num_tokens_per_microbatch,
        "labels": context.num_tokens_per_microbatch,
        "positions": context.num_tokens_per_microbatch,
    }
    padding_struct = {
        # pyrefly: ignore [missing-attribute]
        "input_ids": getattr(context.tokenizer, "pad_id", 0),
        "labels": IGNORE_INDEX,
        "positions": 0,
    }
    meta_features = [
        "labels",
        "positions",
        "pixel_values",
        "pixel_values_videos",
        "waveforms",
    ]
    for name, pad_value in extra.items():
        length_struct[name] = context.num_tokens_per_microbatch
        padding_struct[name] = pad_value
        meta_features.append(name)
    dataset = grain.experimental.FirstFitPackIterDataset(
        dataset,
        length_struct=length_struct,
        padding_struct=padding_struct,
        num_packing_bins=self.num_packing_bins,
        meta_features=tuple(meta_features),
        seed=dataset_iteration_policy.seed,
        shuffle_bins=dataset_iteration_policy.shuffle,
    )
    return dataset.map(
        partial(_packing_output, extra=extra, max_context_length=context.max_context_length)
    )


MMSamplePackingConfig.build = build


_original_collate_call = _mm_collator.MultiModalCollator.__call__


def _call_with_token_fields(self, rows):
    """Pad configured per-token sidecar fields into ``model_kwargs``."""
    microbatch = _original_collate_call(self, rows)
    fields = getattr(self, "token_fields", ())
    if fields:
        seq_len = microbatch.input.shape[-1] if microbatch.input.ndim > 1 else microbatch.input.shape[0]
        pad_values = getattr(self, "token_field_pad_values", {})
        for name in fields:
            arrays = [torch.as_tensor(row[name]) for row in rows]
            padded = torch.full((seq_len,), pad_values.get(name, -1), dtype=arrays[0].dtype)
            offset = 0
            for array in arrays:
                take = min(array.numel(), seq_len - offset)
                padded[offset : offset + take] = array[:take]
                offset += take
            microbatch.model_kwargs[name] = padded
    return microbatch


_mm_collator.MultiModalCollator.__call__ = _call_with_token_fields
