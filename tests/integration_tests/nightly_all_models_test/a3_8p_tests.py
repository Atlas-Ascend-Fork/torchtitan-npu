# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A3 8P DeepSeek-V4 Flash Eager regression: Muon and AdamW."""

from tests.integration_tests import OverrideDefinitions


def build_test_list() -> list[OverrideDefinitions]:
    common = dict(
        ngpu=8,
        expected_steps=(tuple(range(1, 6)),),
        check_loss=False,
        timeout=7200,
    )
    env_vars = {
        "MODULE": "tests.integration_tests.nightly_all_models_test.recipes",
        "ASCEND_SET_ENV_PATH": "/mnt/share/Ascend/20260805101249091/ascend-toolkit/latest/set_env.sh",
        "HF_ASSETS_PATH": "/mnt/share/models/DeepSeek-V4-Flash-bf16",
        # Use the writable NFS volume for Hugging Face caches on A3.
        "HF_HOME": "/mnt/share/ci_tests/.lite-actions-hf-cache",
        "HF_DATASETS_CACHE": "/mnt/share/ci_tests/.lite-actions-hf-cache/datasets",
    }
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a3_8p_example",
            test_descr="DeepSeek-V4 Flash A3 8P Muon Eager, 5 steps",
            env_vars={**env_vars, "CONFIG": "dsv4_flash_a3_8p_example"},
            **common,
        ),
        OverrideDefinitions(
            test_name="dsv4_flash_a3_8p_adamw",
            test_descr="DeepSeek-V4 Flash A3 8P AdamW Virtual Optimizer Eager, 5 steps",
            env_vars={**env_vars, "CONFIG": "dsv4_flash_a3_8p_adamw"},
            **common,
        ),
    ]
