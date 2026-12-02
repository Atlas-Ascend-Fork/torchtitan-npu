# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Build with the OpenCANN source revision as the context.
ARG BASE_IMAGE=quay.io/ascend/cann:9.3.0-beta.1-a3-ubuntu22.04-py3.12@sha256:7713f959d3a160829a9c671b6b0710115fb87267fddad7c33fa248ea9c51e00c
FROM ${BASE_IMAGE}

ARG OBS_BASE=https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master/20261201/aarch64
ARG PTA_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/master/20261105.3/pytorch_master_py312.tar.gz
ARG PTA_NPU_WHEEL_BUNDLE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v2.15.0/20261116.4/pytorch_v2.15.0_py312.tar.gz
ENV PATH="/opt/torchtitan-venv/bin:/usr/local/python3.12.16/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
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
    CXXFLAGS="-std=c++20" \
    TORCHTITAN_DIR=/opt/torchtitan-ci
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Clear the base image's CANN environment before installing the December 1 packages.
RUN <<'BASH'
set -eu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends file libblas3 patchelf unzip wget
rm -rf /var/lib/apt/lists/*
sed -i '\|^source /usr/local/Ascend/|d' /etc/profile /root/.bashrc
rm -rf /usr/local/Ascend/{ascend-toolkit,cann,cann-9.3.0-beta.1,nnal}
python3.12 -m venv /opt/torchtitan-venv
python3.12 -m pip install --no-cache-dir attrs cython numpy==1.26.4 decorator sympy cffi pyyaml pathlib2 psutil protobuf scipy requests absl-py
build_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${build_dir}"' EXIT
export TMPDIR="${build_dir}/tmp"
mkdir -p "${TMPDIR}" /opt/cann-ci
cd "${build_dir}"
test "$(uname -m)" = aarch64
toolkit=Ascend-cann-toolkit_9.3.0_linux-aarch64.run
# The ATB runtime uses the pinned November 25 NNAL installer.
nnal=Ascend-cann-nnal_9.3.0~weekly.20261125.01_linux-aarch64.run
cann_installers=(
    "${OBS_BASE%/}/$toolkit"
    "${OBS_BASE%/}/Ascend-cann-A3-ops_9.3.0_linux-aarch64.run"
    "https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/20261125000323343/$nnal"
)
for url in "${cann_installers[@]}"; do
    package="${url##*/}"
    wget --no-proxy --no-verbose --tries=5 -O "$package" "$url"
    bash "$package" --quiet --install --install-for-all --install-path=/opt/cann-ci
    rm -f "$package"
    if [[ "$package" == "$toolkit" ]]; then
        set +u
        source /opt/cann-ci/cann-9.3.0/set_env.sh
        set -u
    fi
done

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
    if [[ "$(uname -m)" == aarch64 ]]; then
        source "${ASCEND_HOME_PATH}/share/info/ascendnpu-ir/bin/set_env.sh" || return 1
        source /opt/cann-ci/nnal/atb/set_env.sh --cxx_abi=1 || return 1
    fi
}
_activate_cann_ci
ACTIVATE
chmod 0755 "${ASCEND_SET_ENV_PATH}"
# Keep the activation path used by the CANN master test scripts.
install -d /usr/local/Ascend/cann
ln -s "${ASCEND_SET_ENV_PATH}" /usr/local/Ascend/cann/set_env.sh
source "${ASCEND_SET_ENV_PATH}"
grep -Fx 'version=9.3.0' "${ASCEND_HOME_PATH}/aarch64-linux/ascend_toolkit_install.info"
printf '%s\n' 9.3.0.20261201 > "${ASCEND_HOME_PATH}/.torchtitan-ci-cann-build"
# Keep installers and installer logs out of the resulting layer.
rm -rf /var/log/ascend_seclog
BASH

RUN --mount=type=bind,target=/mnt/torchtitan-ci <<'BASH'
set -eu
build_dir="$(mktemp -d)"
trap 'cd / && rm -rf -- "${build_dir}"' EXIT
export TMPDIR="${build_dir}/tmp"
mkdir "${TMPDIR}"
cd "${build_dir}"
source_requirements=/mnt/torchtitan-ci/requirements.txt
torch_version=$(sed -n 's/^torch==//p' "$source_requirements")
torch_npu_version=2.15.0.dev20261116
wheel_tag="cp312-cp312-manylinux_2_28_$(uname -m)"
torch_wheel="torch-${torch_version}-${wheel_tag}.whl"
torch_npu_wheel="torch_npu-${torch_npu_version}-${wheel_tag}.whl"
curl -fsSL "${PTA_WHEEL_BUNDLE}" | tar -xzf - "$torch_wheel"
curl -fsSL "${PTA_NPU_WHEEL_BUNDLE}" | tar -xzf - "$torch_npu_wheel"
# Keep pip from resolving the older torch_npu pin in the OpenCANN checkout.
requirements="$build_dir/requirements.txt"
sed -E "s/^torch_npu==[^[:space:]]+/torch_npu==${torch_npu_version}/" "$source_requirements" > "${requirements}"
python3.12 -m pip install --no-cache-dir --no-deps ./*.whl
rm -f ./*.whl
source /mnt/torchtitan-ci/.ci/setup_torchtitan.sh
_setup_torchtitan "${build_dir}/torchtitan"
python3.12 -m pip install --no-cache-dir ./torchtitan numpy==1.26.4 \
    -r "${requirements}" -r /mnt/torchtitan-ci/requirements-dev.txt
python3.12 -m pip install --no-cache-dir esdk-obs-python
mkdir -p "${TORCHTITAN_DIR}/tests/assets/"{tokenizer,cc12m_test}
cp torchtitan/tests/assets/tokenizer/tokenizer{,_config}.json "${TORCHTITAN_DIR}/tests/assets/tokenizer/"
cp torchtitan/tests/assets/cc12m_test/cc12m-train-0000.tar "${TORCHTITAN_DIR}/tests/assets/cc12m_test/"
BASH

ENTRYPOINT ["/bin/bash", "-c", "source \"${ASCEND_SET_ENV_PATH}\" && exec \"$@\"", "--"]
CMD ["bash"]
