# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Composition of native V4 component overrides through the trainer config."""

import copy

import pytest
import torch
from torchtitan.config import apply_overrides
from torchtitan.models.common import ComplexRoPE, RMSNorm
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.deepseek_v4.compressor import Compressor

from torchtitan_npu.models.deepseek_v4.attention import Attention
from torchtitan_npu.models.deepseek_v4.compressor import Indexer, InnerIndexer
from torchtitan_npu.override.common.rms_norm import AscRMSNorm
from torchtitan_npu.override.common.rope import AscComplexRoPE, AscPartialComplexRoPE
from torchtitan_npu.override.deepseek_v4.compressor.ascendc import AscCompressor
from torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc import AscCompressedSparseInnerAttention
from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import LocalTokenDispatcher
from torchtitan_npu_recipes.tests.models.deepseek_v4 import (
    deepseek_v4_flash_43layers_16experts_eager_bf16,
    deepseek_v4_flash_43layers_16experts_eager_fp8,
)


def test_component_overrides_keep_native_outer_modules_and_checkpoint_schema():
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(num_mtp_layers=1)
    original = copy.deepcopy(config.model)
    attentions = [node for _, node, _, _ in config.model.traverse(Attention.Config)]
    indexers = [node for _, node, _, _ in config.model.traverse(Indexer.Config)]
    attention_ids, indexer_ids = [id(node) for node in attentions], [id(node) for node in indexers]
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.common.rope",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        ("torchtitan_npu.override.deepseek_v4.sparse_attn.asc", {"num_heads": 16, "index_num_heads": 8}),
    ]

    apply_overrides(config.override, config)

    assert [id(node) for _, node, _, _ in config.model.traverse(Attention.Config)] == attention_ids
    assert [id(node) for _, node, _, _ in config.model.traverse(Indexer.Config)] == indexer_ids
    assert all(type(node) is Attention.Config for node in attentions)
    assert all(isinstance(node.inner_attention, AscCompressedSparseInnerAttention.Config) for node in attentions)
    assert all(type(node.inner_indexer) is InnerIndexer.Config for node in indexers)
    assert all(type(node) is AscCompressor.Config for _, node, _, _ in config.model.traverse(Compressor.Config))
    assert all(type(node) is AscRMSNorm.Config for _, node, _, _ in config.model.traverse(RMSNorm.Config))
    assert all(type(node) is AscComplexRoPE.Config for _, node, _, _ in config.model.traverse(ComplexRoPE.Config))
    assert all(type(node.q_b_norm) is AscRMSNorm.Config for node in attentions)
    assert all(not node.q_b_norm.elementwise_affine for node in attentions)
    with torch.device("meta"):
        before = original.build().state_dict()
        after = config.model.build().state_dict()
    assert {name: (tensor.shape, tensor.dtype) for name, tensor in after.items()} == {
        name: (tensor.shape, tensor.dtype) for name, tensor in before.items()
    }


def test_query_norm_preserves_reference_bf16_rounding_and_gradients():
    config = deepseek_v4_flash_43layers_16experts_eager_bf16().model.layers[0].attention.q_b_norm
    norm = config.build()
    generator = torch.Generator().manual_seed(42)
    reference = torch.randn(7, 16, 512, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    actual_input = reference.detach().clone().requires_grad_()
    cotangent = torch.randn(reference.shape, generator=generator, dtype=reference.dtype)
    expected = reference * torch.rsqrt(reference.square().mean(-1, keepdim=True) + config.eps)
    actual = norm(actual_input)
    expected.backward(cotangent)
    actual.backward(cotangent)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_input.grad, reference.grad, rtol=0, atol=0)
    assert not norm.state_dict()


def _assert_partial_rope_and_rms_norm_overrides(model_config) -> None:
    assert all(type(node) is AscRMSNorm.Config for _, node, _, _ in model_config.traverse(RMSNorm.Config))
    for _, layer_attn, _, _ in model_config.traverse(Attention.Config):
        assert type(layer_attn.rope) is AscPartialComplexRoPE.Config
        assert layer_attn.rope.split == layer_attn.head_dim - layer_attn.rope_head_dim
        if layer_attn.indexer is not None:
            assert type(layer_attn.indexer.rope) is AscPartialComplexRoPE.Config
            assert layer_attn.indexer.rope.split == layer_attn.indexer.index_head_dim - layer_attn.indexer.rope_head_dim
            assert type(layer_attn.indexer.compressor.rope) is AscComplexRoPE.Config
            assert getattr(layer_attn.indexer.compressor.rope, "split", 0) == 0
        for cmp_cfg in (layer_attn.compressor, layer_attn.compressor_128):
            if cmp_cfg is not None:
                assert type(cmp_cfg.rope) is AscComplexRoPE.Config
                assert getattr(cmp_cfg.rope, "split", 0) == 0


def test_partial_rope_override_covers_attention_and_indexer_without_conflict():
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(num_mtp_layers=1)
    original = copy.deepcopy(config.model)
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.common.rope_partial",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
    ]

    apply_overrides(config.override, config)

    _assert_partial_rope_and_rms_norm_overrides(config.model)
    with torch.device("meta"):
        before = original.build().state_dict()
        after = config.model.build().state_dict()
    assert {name: (tensor.shape, tensor.dtype) for name, tensor in after.items()} == {
        name: (tensor.shape, tensor.dtype) for name, tensor in before.items()
    }


def test_fp8_kv_norm_and_partial_rope_overrides_cover_all_sites_without_conflict():
    # TorchAO-NPU is an optional dependency; skip the FP8 KV-norm converter path when absent.
    pytest.importorskip("torchao_npu")
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

    config = deepseek_v4_flash_43layers_16experts_eager_fp8(num_mtp_layers=1)
    # Neither DeepEPTokenDispatcher nor AscDeepEPTokenDispatcher builds on CPU without deep_ep/CANN.
    for _, experts, _, _ in config.model.traverse(RoutedExperts.Config):
        d = experts.token_dispatcher
        experts.token_dispatcher = LocalTokenDispatcher.Config(
            num_experts=d.num_experts,
            top_k=d.top_k,
            absorb_router_scores=d.absorb_router_scores,
        )
    original = copy.deepcopy(config.model)
    config.model = apply_quantization_converter(
        config.model,
        config.extension.quantization,
        model_compile_enabled=False,
        override_config=config.override,
    )
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.common.rope_partial",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
    ]

    apply_overrides(config.override, config)

    _assert_partial_rope_and_rms_norm_overrides(config.model)
    with torch.device("meta"):
        before = original.build().state_dict()
        built_model = config.model.build()
        after = built_model.state_dict()
    attentions = [mod for mod in built_model.modules() if isinstance(mod, Attention)]
    assert len(attentions) == len(built_model.layers) + len(built_model.mtp_layers) > 0
    for attn in attentions:
        assert isinstance(attn.kv_norm, AscRMSNorm)
        assert type(attn.kv_norm).__name__ == "FakeQuantizedAscRMSNorm"
    assert {name: (tensor.shape, tensor.dtype) for name, tensor in after.items()} == {
        name: (tensor.shape, tensor.dtype) for name, tensor in before.items()
    }


def test_rope_and_rope_partial_overrides_conflict_when_both_enabled():
    config = deepseek_v4_flash_43layers_16experts_eager_bf16()
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rope",
        "torchtitan_npu.override.deepseek_v4.common.rope_partial",
    ]
    with pytest.raises(ValueError, match="both claim node"):
        apply_overrides(config.override, config)
