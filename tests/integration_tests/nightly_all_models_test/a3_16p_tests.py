# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A3 two-node 16P DeepSeek-V4 Flash AdamW Eager test."""

from tests.integration_tests import OverrideDefinitions


def build_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a3_16p_example",
            test_descr="DeepSeek-V4 Flash two-node 16P AdamW Eager, 5 steps",
            ngpu=8,
            nnodes=2,
            train_script="scripts/run_train_multinodes.sh",
            env_vars={
                "MODULE": "tests.integration_tests.nightly_all_models_test.recipes",
                "CONFIG": "dsv4_flash_a3_16p_example",
                "ASCEND_SET_ENV_PATH": "/mnt/share/Ascend/20260805101249091/ascend-toolkit/latest/set_env.sh",
                "HF_ASSETS_PATH": "/mnt/share/models/DeepSeek-V4-Flash-bf16",
                # Use the writable NFS volume for Hugging Face caches on A3.
                "HF_HOME": "/mnt/share/ci_tests/.lite-actions-hf-cache",
                "HF_DATASETS_CACHE": "/mnt/share/ci_tests/.lite-actions-hf-cache/datasets",
                "MASTER_PORT": "6316",
                "HCCL_IF_BASE_PORT": "30160",
                # The Triton backend can register aten.erfc twice on this runtime.
                "TORCHINDUCTOR_NPU_BACKEND": "ascendc",
            },
            expected_steps=(tuple(range(1, 6)),),
            check_loss=False,
        ),
    ]
