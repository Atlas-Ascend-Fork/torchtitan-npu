# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build from the repository root for linux/amd64 on Ascend 950.
ARG BASE_IMAGE=quay.io/ascend/cann:9.3.0-beta.1-950-ubuntu22.04-py3.12@sha256:67b238e3ad43c5f4efcc5720246e7dc7b7b04ebc0a99baee028aef69ee272e27
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL

ARG OBS_BASE=https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master/20261201/x86_64
ENV PATH="/usr/local/python3.12.16/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    PYTHONPATH="" \
    LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver" \
    CMAKE_PREFIX_PATH="" \
    ASCEND_HOME_PATH="" \
    ASCEND_TOOLKIT_HOME="" \
    ASCEND_TOOLKIT_LATEST_HOME="" \
    ASCEND_OPP_PATH="" \
    ASCEND_AICPU_PATH="" \
    TOOLCHAIN_HOME="" \
    ATB_HOME_PATH="" \
    ASCEND_SET_ENV_PATH=/opt/cann-ci/activate.sh \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    CXXFLAGS="-std=c++20"
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Clear the base image's CANN environment before installing the December 1 packages.
RUN <<'BASH'
set -eu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ccache file libblas3 patchelf unzip wget
rm -rf /var/lib/apt/lists/*
sed -i '\|^source /usr/local/Ascend/|d' /etc/profile /root/.bashrc
rm -rf /usr/local/Ascend/{ascend-toolkit,cann,cann-9.3.0-beta.1,nnal}
python3.12 -m pip install --no-cache-dir attrs cython numpy==1.26.4 decorator sympy cffi pyyaml pathlib2 psutil protobuf scipy requests absl-py esdk-obs-python
BASH

RUN <<'BASH'
set -eu
test "$(uname -m)" = x86_64
build_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${build_dir}"' EXIT
cd "${build_dir}"
export TMPDIR="${build_dir}/tmp"
mkdir -p "${TMPDIR}" /opt/cann-ci
# These two vendor scripts lack a leading shebang. Invoke them with Bash
# when BuildKit runs x86 executables through its user-mode emulator.
if [[ -x /dev/.buildkit_qemu_emulator ]]; then
    export BASH_ENV="${build_dir}/runfile-bash-env"
    cat > "${BASH_ENV}" <<'EMULATED_BASH'
function ./main_msaccucmp.sh { /bin/bash ./main_msaccucmp.sh "$@"; }
function share/info/pto_as/script/cleanup.sh { /bin/bash share/info/pto_as/script/cleanup.sh "$@"; }
EMULATED_BASH
fi
package=Ascend-cann-toolkit_9.3.0_linux-x86_64.run
wget --no-proxy --no-verbose --tries=5 -O "$package" "${OBS_BASE%/}/$package"
bash "$package" --quiet --install --install-for-all --install-path=/opt/cann-ci
BASH

RUN <<'BASH'
set -eo pipefail
source /opt/cann-ci/cann-9.3.0/set_env.sh
build_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${build_dir}"' EXIT
cd "${build_dir}"
export TMPDIR="${build_dir}/tmp"
mkdir -p "${TMPDIR}"
package=Ascend-cann-950-ops_9.3.0_linux-x86_64.run
wget --no-proxy --no-verbose --tries=5 -O "$package" "${OBS_BASE%/}/$package"
bash "$package" --quiet --install --install-for-all --install-path=/opt/cann-ci
BASH

RUN <<'BASH'
set -eu
cat > "${ASCEND_SET_ENV_PATH}" <<'ACTIVATE'
#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Vendor environment scripts read optional variables in strict-mode callers.
_activate_cann_ci() {
    local -
    set +u
    source /opt/cann-ci/cann-9.3.0/set_env.sh || return 1
    source "${ASCEND_HOME_PATH}/share/info/ascendnpu-ir/bin/set_env.sh" || return 1
}
_activate_cann_ci
ACTIVATE
chmod 0755 "${ASCEND_SET_ENV_PATH}"
# Keep the activation path used by the CANN master test scripts.
install -d /usr/local/Ascend/cann
ln -s "${ASCEND_SET_ENV_PATH}" /usr/local/Ascend/cann/set_env.sh
source "${ASCEND_SET_ENV_PATH}"
grep -Fx 'version=9.3.0' "${ASCEND_HOME_PATH}/x86_64-linux/ascend_toolkit_install.info"
printf '%s\n' 9.3.0.20261201 > "${ASCEND_HOME_PATH}/.torchtitan-ci-cann-build"
# Keep installers and installer logs out of the resulting layer.
rm -rf /var/log/ascend_seclog
BASH

ARG PTA_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/master/20261105.3/pytorch_master_py312.tar.gz
ARG PTA_NPU_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v2.15.0/20261116.4/pytorch_v2.15.0_py312.tar.gz
RUN --mount=type=bind,source=requirements.txt,target=/mnt/requirements.txt \
    --mount=type=bind,source=requirements-dev.txt,target=/mnt/requirements-dev.txt <<'BASH'
#!/bin/bash
set -euo pipefail
work_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${work_dir}"' EXIT
cd "${work_dir}"
source_requirements=/mnt/requirements.txt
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
    -r requirements.txt -r /mnt/requirements-dev.txt
BASH

ENTRYPOINT ["/bin/bash", "-c", "source \"${ASCEND_SET_ENV_PATH}\" && exec \"$@\"", "--"]
CMD ["bash"]
