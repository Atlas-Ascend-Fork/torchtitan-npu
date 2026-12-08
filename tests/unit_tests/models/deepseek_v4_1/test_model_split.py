# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text and multimodal model structure, routing and recipe configuration."""

import dataclasses
import importlib

import pytest
import torch
import torch.nn as nn
from torchtitan.components.data import GrainDataLoader
from torchtitan.config.parallelism import ParallelismConfig

from tests.unit_tests.models.mtp_test_utils import build_cpu_model
from torchtitan_npu.models.deepseek_v4_1.model import (
    DeepSeekV41Model,
    DeepSeekV41MultimodalModel,
    DeepSeekV41TransformerBlock,
)


@pytest.fixture(scope="module")
def registry():
    return importlib.import_module("torchtitan_npu.models.deepseek_v4_1.flavors")


@pytest.fixture(scope="module")
def recipes():
    return importlib.import_module("torchtitan_npu_recipes.tests.models.deepseek_v4_1")


def _flavors(registry):
    return {
        "text": registry.build_model_config("deepseek_v4_1_debugmodel_text"),
        "multimodal": registry.build_model_config("deepseek_v4_1_debugmodel"),
    }


def test_only_the_multimodal_half_carries_vision_parameters(registry):
    """`bias_vl` and the vision widths are the vision half's, not the text half's.

    The block itself declares no modality: it takes an ``image_mask`` and defaults it to
    ``None``, which is what a text-only forward passes, so a per-layer enable flag would
    be a second way to say what the argument already says.
    """
    text, multimodal = _flavors(registry).values()
    assert not any(layer.feed_forward.router.vision_enabled for layer in text.layers)
    assert all(layer.feed_forward.router.vision_enabled for layer in multimodal.layers)
    assert "vision_enabled" not in {field.name for field in dataclasses.fields(DeepSeekV41TransformerBlock.Config)}
    assert not hasattr(text, "vision_encoder")
    assert multimodal.vision_encoder.dim == 128


def test_multimodal_rejects_context_parallel(registry, recipes):
    parallelism = ParallelismConfig(context_parallel_degree=2)
    config = registry.build_model_config("deepseek_v4_1_debugmodel", parallelism=parallelism, seq_len=512)
    with torch.device("meta"):
        model = config.build()
    with pytest.raises(NotImplementedError, match="TP=CP=PP=1"):
        model.parallelize(parallelism=parallelism)


def test_text_recipe_builds_the_text_stack_and_loader(recipes):
    """The text flavor constructor pairs the text model with the text loader and its alignment."""
    trainer = recipes._make_trainer_config("deepseek_v4_1_debugmodel_text")
    assert isinstance(trainer.model, DeepSeekV41Model.Config)
    assert not isinstance(trainer.model, DeepSeekV41MultimodalModel.Config)
    assert type(trainer.dataloader).__name__ == "Config"
    assert isinstance(trainer.dataloader, GrainDataLoader.Config)
    assert trainer.dataloader.dataset.dataset.processor.per_doc_alignment == 2

    multimodal = recipes.deepseek_v4_1_debugmodel_multimodal()
    assert isinstance(multimodal.model, DeepSeekV41MultimodalModel.Config)
    assert multimodal.dataloader.dataset.processor.per_doc_alignment == 2


@pytest.mark.parametrize(
    ("flavor", "multimodal"),
    [
        ("deepseek_v4_1_debugmodel", True),
        ("deepseek_v4_1_debugmodel_text", False),
        ("deepseek_v4_1_flash_40layers_16experts_vision", True),
        ("deepseek_v4_1_flash_40layers_16experts_text", False),
        ("deepseek_v4_1_flash_40layers_24experts_multimodal", True),
        ("deepseek_v4_1_flash_40layers_24experts_text", False),
    ],
)
def test_every_registered_flavor_declares_its_modality(registry, flavor, multimodal):
    """A flavor name and the class it builds cannot drift apart silently."""
    assert flavor in registry.MODEL_FLAVORS, sorted(registry.MODEL_FLAVORS)
    config = registry.MODEL_FLAVORS[flavor]()
    assert isinstance(config, DeepSeekV41MultimodalModel.Config) is multimodal, flavor
    assert ("_text" in flavor) is not multimodal, flavor


_FLASH_FLAVORS = {
    (16, "multimodal"): "deepseek_v4_1_flash_40layers_16experts_vision",
    (16, "text"): "deepseek_v4_1_flash_40layers_16experts_text",
    (24, "multimodal"): "deepseek_v4_1_flash_40layers_24experts_multimodal",
    (24, "text"): "deepseek_v4_1_flash_40layers_24experts_text",
}


@pytest.mark.parametrize("num_experts", [16, 24], ids=["16experts", "24experts"])
@pytest.mark.parametrize("modality", ["multimodal", "text"])
def test_flash_recipe_sets_expert_count_in_every_layer(registry, num_experts, modality):
    config = registry.MODEL_FLAVORS[_FLASH_FLAVORS[num_experts, modality]]()

    assert len(config.layers) == 40
    assert isinstance(config, DeepSeekV41MultimodalModel.Config) is (modality == "multimodal")
    for layer in config.layers:
        assert layer.feed_forward.num_experts == num_experts
        assert layer.feed_forward.router.num_experts == num_experts
        assert layer.feed_forward.router.gate.out_features == num_experts
        assert layer.feed_forward.routed_experts.w13.group_size == num_experts
        assert layer.feed_forward.routed_experts.w2.group_size == num_experts
