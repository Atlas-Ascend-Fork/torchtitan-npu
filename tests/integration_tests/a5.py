# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-node integration cases for Ascend 950 (A5)."""

from tests.integration_tests import OverrideDefinitions


def build_a5_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a5_4p_ep4_eager",
            test_descr="DeepSeek-V4 Flash A5 4P, EP4/FSDP4 block-FP8 eager, 2 steps",
            ngpu=4,
            env_vars={
                "MODULE": "tests.integration_tests.v4_optional_recipes",
                "CONFIG": "dsv4_flash_a5_4p_ep4_eager",
            },
            expected_steps=((1, 2),),
            check_loss=False,  # This quantized recipe has no frozen numerical baseline.
            timeout=900,
        )
    ]
