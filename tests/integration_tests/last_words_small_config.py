# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the LICENSE file.

"""Four-NPU TorchFT recipe used by all arms, including the pre-feature baseline."""

import os

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_npu.config import CompileConfig, ModelCompileConfig
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel
from torchtitan_npu_recipes.torchft.deepseek_v4 import _torchft_flash_config


def deepseek_v4_small_torchft():
    seq_len = int(os.environ["LAST_WORDS_TEST_SEQ_LEN"])
    base = deepseek_v4_debugmodel(
        num_mtp_layers=1,
        seq_len=seq_len,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
    )
    config = _torchft_flash_config(base, expert_parallel_degree=2, data_parallel_shard_degree=2, global_batch_size=8)
    config.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    config.training.steps = int(os.environ["LAST_WORDS_TEST_STEPS"])
    config.checkpointer.interval = int(os.environ["LAST_WORDS_TEST_INTERVAL"])
    config.checkpointer.last_save_model_only = False
    config.checkpointer.keep_latest_k = 2
    config.metrics.log_freq = 1
    config.debug.deterministic = os.environ["LAST_WORDS_TEST_SCENARIO"] == "numerical"
    config.debug.seed = 42 if config.debug.deterministic else 1234
    if os.environ.get("LAST_WORDS_RECIPE") == "npu":
        config.override.imports = [
            "torchtitan_npu.override.common.rms_norm.asc",
            "torchtitan_npu.override.common.rope.asc_complex",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
            (
                "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
                {"num_heads": 16, "index_num_heads": 8},
            ),
            "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
            "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
            "torchtitan_npu.override.common.token_dispatcher.asc",
        ]
    ft = config.fault_tolerance
    ft.process_group_timeout_ms = 60000
    if backend := os.environ.get("LAST_WORDS_COMPILE_BACKEND"):
        components = os.environ.get("LAST_WORDS_COMPILE_COMPONENTS", "model")
        if components not in ("model", "model,loss"):
            raise ValueError("Compile validation supports model or model,loss")
        config.compile = CompileConfig(
            components=["loss"] if components == "model,loss" else [], model=ModelCompileConfig(backend=backend)
        )
        ft.process_group_timeout_ms = 300000
        ft.quorum_warmup_timeout_ms = 600000
        ft.quorum_timeout_seconds = 300
        config.comm.init_timeout_seconds = 900
        config.comm.train_timeout_seconds = 600
    if os.environ["LAST_WORDS_TEST_PHASE"] in ("current_on", "fault", "resume"):
        ft.enable_elastic = False
        ft.last_words.enable = True
        ft.last_words.run_id = os.environ["LAST_WORDS_TEST_RUN_ID"]
        ft.last_words.heartbeat_timeout_seconds = 30
        ft.last_words.timeout_seconds = 180
        if resume_path := os.environ.get("LAST_WORDS_TEST_RESUME_PATH"):
            ft.last_words.resume_path = resume_path
    return config


def describe_model(config):
    model = config.model
    return {
        "dim": model.dim,
        "vocab_size": model.vocab_size,
        "n_layers": len(model.layers),
        "mtp_layers": len(model.mtp_layers),
        "compress_ratios": list(model.compress_ratios),
        "expert_parallel_degree": config.parallelism.expert_parallel_degree,
        "data_parallel_shard_degree": config.parallelism.data_parallel_shard_degree,
        "tokens_per_step": config.training.num_tokens_per_train_step,
        "tokens_per_microbatch": config.training.num_tokens_per_microbatch_per_dp_rank,
        "seq_len": config.training.max_context_length,
    }
