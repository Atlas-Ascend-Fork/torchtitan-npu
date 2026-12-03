# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build from the repository root. Use linux/amd64 for UT, linux/arm64 for A3.
ARG BASE_IMAGE=quay.io/ascend/cann:9.3.0-beta.1-a3-ubuntu22.04-py3.12@sha256:7713f959d3a160829a9c671b6b0710115fb87267fddad7c33fa248ea9c51e00c
FROM ${BASE_IMAGE}

ENV ASCEND_SET_ENV_PATH=/usr/local/Ascend/cann/set_env.sh

ARG PTA_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/master/20261105.3/pytorch_master_py312.tar.gz
ARG PTA_NPU_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v2.15.0/20261116.4/pytorch_v2.15.0_py312.tar.gz
RUN --mount=type=bind,target=/mnt/requirements <<'BASH'
#!/bin/bash
set -euo pipefail
work_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${work_dir}"' EXIT
cd "${work_dir}"
source_requirements=/mnt/requirements/requirements.txt
torch_version=$(sed -n 's/^torch==//p' "$source_requirements")
torch_npu_version=2.15.0.dev20261116
wheel_tag="cp312-cp312-manylinux_2_28_$(uname -m)"
torch_wheel="torch-${torch_version}-${wheel_tag}.whl"
torch_npu_wheel="torch_npu-${torch_npu_version}-${wheel_tag}.whl"
curl -fsSL "${PTA_WHEEL_BUNDLE}" | tar -xzf - "$torch_wheel" "$torch_wheel.sha256"
curl -fsSL "${PTA_NPU_WHEEL_BUNDLE}" | tar -xzf - "$torch_npu_wheel" "$torch_npu_wheel.sha256"
sed 's|  /workspace/|  |' "$torch_wheel.sha256" "$torch_npu_wheel.sha256" | sha256sum -c -
sed -E "s/^torch_npu==[^[:space:]]+/torch_npu==${torch_npu_version}/" "$source_requirements" > requirements.txt
python3.12 -m pip install --no-cache-dir --no-compile ./*.whl numpy==1.26.4 torchft==0.2.0 \
    --find-links https://cann-ai.obs.cn-north-4.myhuaweicloud.com/torchtitan-npu/simple/torchft/index.html \
    -r requirements.txt -r /mnt/requirements/requirements-dev.txt
BASH

# The shared redis-cache action invokes sudo and this ccache path.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ccache libhiredis-dev redis-tools sudo \
    && mkdir -p /usr/local/ccache/bin \
    && ln -sf /usr/bin/ccache /usr/local/ccache/bin/ccache \
    && rm -rf /var/lib/apt/lists/*

CMD ["bash"]
