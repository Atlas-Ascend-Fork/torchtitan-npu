# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native TorchTitan configurations for the Nightly DeepSeek-V4 Flash cases."""

import os

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_npu_recipes.tests.models.deepseek_v4 import (
    _eager_optimizer,
    deepseek_v4_flash_43layers_16experts_eager_bf16,
)

_SWAP_OPTIMIZER = "torchtitan_npu.override.common.optimizer.swap_optimizer"


def _nightly_flash_config(*, parallelism: ParallelismConfig | None = None):
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        parallelism=parallelism,
        hf_assets_path=os.environ["HF_ASSETS_PATH"],
    )
    config.training.steps = 5
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    phase = os.environ.get("TT_NPU_INTEGRATION_PHASE", "0")
    config.metrics.save_tb_folder = f"tb_phase_{phase}"
    return config


def dsv4_flash_a3_8p_example():
    return _nightly_flash_config()


def dsv4_flash_a3_8p_adamw():
    config = _nightly_flash_config()
    config.optim.optimizer = _eager_optimizer(config.model, name="AdamW")
    config.override.imports.remove(_SWAP_OPTIMIZER)
    # The full 4K case needs swap-backed AdamW moments on eight NPUs.
    config.override.imports.append("torchtitan_npu.override.common.optimizer.virtual")
    return config


def dsv4_flash_a3_16p_example():
    config = _nightly_flash_config(
        parallelism=ParallelismConfig(
            expert_parallel_degree=16,
            data_parallel_shard_degree=16,
            data_parallel_replicate_degree=1,
            fsdp_reshard_after_forward="always",
        )
    )
    config.optim.optimizer = _eager_optimizer(config.model, name="AdamW")
    config.override.imports.remove(_SWAP_OPTIMIZER)
    # The previous global batch of 128 sequences uses the same 4K sequence length.
    config.training.num_tokens_per_train_step = 128 * config.training.max_context_length
    config.comm.init_timeout_seconds = 600
    return config
