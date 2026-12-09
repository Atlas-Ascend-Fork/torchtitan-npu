# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export CXXFLAGS="${CXXFLAGS:-} -std=c++20"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

export PYTHON_BIN="${PYTHON_BIN:-python3.12}"

result=0
"${PYTHON_BIN}" -m pytest -v --tb=short tests/unit_tests || result=1
bash experiments/torchao-npu/scripts/run_tests.sh cpu || result=1
exit "${result}"
