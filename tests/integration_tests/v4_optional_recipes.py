# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native configurations for optional DeepSeek-V4 integration suites."""

import os

from torchtitan.components.optim import EMA
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu_recipes.tests.ci.deepseek_v4 import deepseek_v4_debugmodel_sft
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel


def _integration_run(config):
    config.training.steps = 2
    config.training.disable_cuda_graphs = True
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def dsv4_mxfp4_communication_fsdp2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=1,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=256,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 256
    config.training.num_tokens_per_train_step = 512
    quantization = config.extension.quantization
    quantization.enable_quantized_training = True
    quantization.recipe = "all_block_fp8"
    quantization.enable_mxfp4_qat = True
    quantization.enable_fsdp_prequantize = True
    quantization.fsdp_prequantize_dtype = "mxfp4"
    return _integration_run(config)


def dsv4_mxfp8_standard_alltoall_ep2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=256,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 256
    config.training.num_tokens_per_train_step = 512
    config.extension.quantization.enable_quantized_training = True
    config.extension.quantization.recipe = "all_block_fp8"
    config.extension.quantization.all_to_all_quant_format = "mxfp8"
    return _integration_run(config)


def dsv4_grain_sft():
    assets = os.environ.get("DSV4_SFT_ASSETS")
    if not assets or not os.environ.get("DSV4_SFT_DATASET"):
        raise ValueError("DSV4_SFT_ASSETS and DSV4_SFT_DATASET are required for the Grain SFT case")
    config = deepseek_v4_debugmodel_sft(
        parallelism=ParallelismConfig(data_parallel_shard_degree=1, expert_parallel_degree=1),
        hf_assets_path=assets,
        seq_len=512,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 512
    config.training.num_tokens_per_train_step = 512
    return _integration_run(config)


def dsv4_ema_ep2_fsdp2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.training.num_tokens_per_train_step = 4096
    config.optim.ema = EMA.Config(decays=[0.5], offload_to_cpu=True)
    config.checkpointer = CheckpointManager.Config(interval=1, last_save_model_only=False)
    return _integration_run(config)
