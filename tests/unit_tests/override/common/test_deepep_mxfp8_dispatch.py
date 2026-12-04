# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU coverage for the high-precision CANN DeepEP override."""

from __future__ import annotations

import pytest

from torchtitan_npu.config.configs import QuantizationExtensionConfig
from torchtitan_npu.override.common import token_dispatcher as npu_token_dispatcher
from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher
from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
    DeepEPTokenDispatcher,
)


def _deep_ep_config() -> DeepEPTokenDispatcher.Config:
    return DeepEPTokenDispatcher.Config(
        num_experts=8,
        top_k=2,
        num_max_tokens_per_rank=64,
        hidden_dim=128,
    )


def test_quantization_config_accepts_mxfp8_all_to_all_format():
    config = QuantizationExtensionConfig(
        enable_quantized_training=True,
        recipe="all_block_fp8",
        all_to_all_quant_format="mxfp8",
    )

    config.validate()

    assert config.all_to_all_quant_format == "mxfp8"


def test_quantization_config_defaults_to_high_precision_all_to_all():
    config = QuantizationExtensionConfig()

    config.validate()

    assert config.all_to_all_quant_format is None


def test_quantization_config_rejects_unknown_all_to_all_format():
    config = QuantizationExtensionConfig(all_to_all_quant_format="fp8")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="all_to_all_quant_format must be None or 'mxfp8'"):
        config.validate()


def test_asc_deepep_keeps_high_precision_dispatch():
    ported = npu_token_dispatcher.asc_deepep(_deep_ep_config())

    assert type(ported) is AscDeepEPTokenDispatcher.Config
    assert not hasattr(ported, "_activation_quant_config")
    assert ported._owner is AscDeepEPTokenDispatcher


def test_asc_deepep_keeps_an_already_adapted_config():
    adapted = AscDeepEPTokenDispatcher.Config(
        num_experts=8,
        top_k=2,
        num_max_tokens_per_rank=64,
        hidden_dim=128,
    )

    assert npu_token_dispatcher.asc_deepep(adapted) is adapted
