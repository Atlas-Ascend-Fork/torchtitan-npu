# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    _make_trainer_config,
    deepseek_v4_1_debugmodel_multimodal,
)

from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model, DeepSeekV41MultimodalModel


@pytest.mark.parametrize(
    "factory,expected_multimodal",
    (
        (lambda: _make_trainer_config("deepseek_v4_1_debugmodel_text"), False),
        (deepseek_v4_1_debugmodel_multimodal, True),
    ),
    ids=("text", "multimodal"),
)
def test_debug_recipe_builds_with_token_budget_and_selective_fp32_parameters(factory, expected_multimodal):
    config = factory()
    config.hf_assets_path = "tests/assets/deepseek_v3"

    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        model = config.model.build()

    assert config.training.num_tokens_per_microbatch_per_dp_rank == 512
    assert config.training.max_context_length == config.model.max_context_length == 512
    assert tuple(model.tok_embeddings.weight.shape) == (129280, 512)
    assert tuple(model.lm_head.weight.shape) == (129280, 512)
    assert len(model.layers) == 40
    assert isinstance(model, DeepSeekV41MultimodalModel) is expected_multimodal
    assert model.config.fp32_param_patterns == config.model.fp32_param_patterns
    assert config.model.fp32_param_patterns == (
        "layers.*.hc_attn_pre.*",
        "layers.*.hc_ffn_pre.*",
        "layers.*.attention.attn_sink",
    )
    assert config.training.mixed_precision_param == "bfloat16"
    assert config.training.mixed_precision_reduce == "float32"
    assert config.training.extension.allow_hf32 is True


@pytest.mark.parametrize("graph_mode", (False, True), ids=("eager", "graph"))
def test_engram_ema_validation(graph_mode: bool) -> None:
    from dataclasses import replace

    from torchtitan.components.optim.ema import EMA
    from torchtitan.config import derive

    from torchtitan_npu.models.deepseek_v4_1.trainer import (
        DeepSeekV41GraphTrainer,
        DeepSeekV41GraphTrainingEngine,
        DeepSeekV41Trainer,
        DeepSeekV41TrainingEngine,
    )

    base = _make_trainer_config("deepseek_v4_1_debugmodel_text")
    if graph_mode:
        base = derive(base, DeepSeekV41GraphTrainer.Config)
        trainer_cls, engine_cls = DeepSeekV41GraphTrainer, DeepSeekV41GraphTrainingEngine
    else:
        trainer_cls, engine_cls = DeepSeekV41Trainer, DeepSeekV41TrainingEngine
    assert isinstance(base, trainer_cls.Config)

    ema_cfg = EMA.Config(decays=[0.999])
    with pytest.raises(NotImplementedError, match="Engram"):
        replace(base, engram_enabled=True, optim=replace(base.optim, ema=ema_cfg))

    allowed = replace(base, engram_enabled=False, optim=replace(base.optim, ema=ema_cfg))
    assert allowed.optim.ema is not None
    assert isinstance(allowed.model, DeepSeekV41Model.Config)
    assert all(layer.engram is None for layer in allowed.model.layers)

    # Post-init mutation (direct Trainer init / apply_overrides) must also fail fast.
    base.optim.ema = ema_cfg
    with pytest.raises(NotImplementedError, match="Engram"):
        trainer_cls(base)
    with pytest.raises(NotImplementedError, match="Engram"):
        engine_cls(base, model_config=base.model, max_num_documents=None, output_dir="/tmp")
