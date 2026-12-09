# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DSV4.1 multimodal data adapter.

The image token protocol and packed batching over TorchTitan's multimodal stack;
the sample parser reads the CC12M WebDataset ``jpg``/``txt`` fields (``cc12m`` /
``cc12m-test``).  Each document is padded to the model's per-document pooling
alignment, so a compressor group never straddles a document edge."""

import copy
from dataclasses import dataclass, replace
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import grain.python as grain
import numpy as np
import torch
from PIL import Image
from torchtitan.components.data import GrainDataLoader, HuggingFaceStreamingSource
from torchtitan.components.data.collators import Collator
from torchtitan.components.data.dataset import SampleProcessor
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import MM_DATASETS, MMSamplePackingConfig
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from torchtitan_npu.models.common.alignment import validate_alignment

from .data import TEXT, ImagePatchProcessor, build_image_token_layout


def _process_mm_sample(sample, tokenizer, *, per_doc_alignment: int = 1, **kwargs):
    image = sample["jpg"]
    if isinstance(image, bytes):
        image = Image.open(BytesIO(image))
    patches, grid = ImagePatchProcessor().from_image(image)
    caption = tokenizer.encode(sample["txt"], add_bos=False, add_eos=False)
    if not caption:
        return None
    image_ids, image_types, _ = build_image_token_layout(
        [tuple(int(value) for value in grid)], span_start=0, vocab_size=tokenizer.get_vocab_size()
    )
    ids = torch.tensor([tokenizer.bos_id, *image_ids.tolist(), *caption, tokenizer.eos_id], dtype=torch.long)
    token_types = [TEXT] + image_types.tolist() + [TEXT] * (len(caption) + 1)
    # Upstream collators concatenate labels as stored, so each document carries
    # its own next-token shift and never supervises the next document's BOS.
    labels = torch.full((ids.numel(),), -100, dtype=torch.long)
    labels[:-1] = ids[1:]
    labels[:-1] = labels[:-1].masked_fill(torch.tensor(token_types[1:], dtype=torch.long) >= 0, -100)
    # One document is one segment here, so the whole sample is padded at once.  The
    # pad stays inside its own document (positions continue; the next BOS still
    # resets) and is unsupervised, so it only rounds the document up to a whole
    # number of pooling groups.
    padding = -ids.numel() % per_doc_alignment
    padding_mask = torch.zeros(ids.numel() + padding, dtype=torch.bool)
    if padding:
        padding_mask[-padding:] = True
    ids = torch.nn.functional.pad(ids, (0, padding))
    labels = torch.nn.functional.pad(labels, (0, padding), value=-100)
    token_types.extend([TEXT] * padding)
    return {
        "input_ids": ids,
        "labels": labels,
        "positions": torch.arange(ids.numel()),
        "padding_mask": padding_mask,
        "token_types": torch.tensor(token_types, dtype=torch.long),
        # The upstream packer preserves this ordered list for every document.
        "pixel_values": [(patches, grid)],
    }


class _V41Collator(MultiModalCollator):
    def __init__(self, *, context):
        self._num_tokens_per_microbatch = context.num_tokens_per_microbatch
        self._max_context_length = getattr(context, "max_context_length", context.num_tokens_per_microbatch)
        self._num_mtp_layers = 0
        self.max_images_per_microbatch = 128
        # Inputs are pre-patchified, so the upstream image counters use unit sizes.
        self.patch_size = 1
        self.temporal_patch_size = 1
        self.spatial_merge_size = 1
        self.tokenizer = SimpleNamespace(pad_id=0, TOKEN_FIELDS=())
        self.build_mrope_positions = False
        self.patch_order = None
        self.waveform_pad_multiple = None
        self.audio_input_channels = None
        self.token_fields = ("token_types",)
        self.token_field_pad_values = {"token_types": TEXT}

    def collate_images(self, all_images):
        patches = torch.cat([patches for patches, _ in all_images], dim=0)
        grid = torch.stack([grid for _, grid in all_images])
        return patches, grid

    def __call__(self, rows):
        microbatch = super().__call__(rows)
        model_kwargs = dict(microbatch.model_kwargs)
        model_kwargs["image_grid"] = model_kwargs.pop("grid_thw")
        model_kwargs.pop("special_tokens", None)
        for key in (
            "pixel_values_videos",
            "grid_thw_videos",
            "waveforms",
            "waveform_lengths",
            "waveform_padded_lengths",
        ):
            if model_kwargs.get(key) is None:
                model_kwargs.pop(key, None)
        microbatch.model_kwargs = model_kwargs
        return microbatch


class _GrainV41Collator(Collator):
    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        pass

    def __init__(self, config: Config, *, context):
        del config
        self.collate = _V41Collator(context=context)

    def __call__(self, rows):
        return self.collate(rows)


@dataclass(frozen=True, kw_only=True, slots=True)
class _V41PackingConfig(MMSamplePackingConfig):
    extra_meta_features = {"padding_mask": True, "token_types": TEXT}


class CaptionProcessor(SampleProcessor):
    """Decode aligned image-caption documents before Grain packing."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        per_doc_alignment: int = 1

    def __init__(self, config: Config, *, context):
        validate_alignment(config.per_doc_alignment, context=context)
        self.tokenizer = context.tokenizer
        self.max_context_length = context.max_context_length
        self.per_doc_alignment = config.per_doc_alignment

    def __call__(self, sample, rng):
        del rng
        processed = _process_mm_sample(sample, self.tokenizer, per_doc_alignment=self.per_doc_alignment)
        if processed is not None and len(processed["input_ids"]) > self.max_context_length:
            return None
        return processed


def caption_dataloader_config(
    *,
    dataset: str = "cc12m-test",
    dataset_path: str | None = None,
    num_packing_bins: int = 0,
    per_doc_alignment: int = 1,
    seed: int = 42,
    shuffle: bool = False,
    repeat: bool = True,
) -> GrainDataLoader.Config:
    """Compose the caption source, processor and collator for the native loader."""
    if dataset not in ("cc12m", "cc12m-test"):
        raise ValueError("V4.1 caption data requires cc12m or cc12m-test jpg/txt samples")
    if num_packing_bins < 0:
        raise ValueError("num_packing_bins must be nonnegative (zero disables packing)")
    samples = copy.deepcopy(MM_DATASETS[dataset])
    if dataset_path is not None:
        source = samples.source
        assert isinstance(source, HuggingFaceStreamingSource.Config)
        samples = replace(samples, source=replace(source, path=dataset_path))
    samples = replace(samples, processor=CaptionProcessor.Config(per_doc_alignment=per_doc_alignment))
    return GrainDataLoader.Config(
        dataset=(
            _V41PackingConfig(dataset=samples, num_packing_bins=num_packing_bins) if num_packing_bins else samples
        ),
        collator=_GrainV41Collator.Config(),
        seed=seed,
        shuffle=shuffle,
        repeat=repeat,
    )
