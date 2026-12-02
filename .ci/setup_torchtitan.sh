# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Shared TorchTitan checkout and Ascend test environment setup for CI entrypoints.

TORCHTITAN_REPOSITORY="${TORCHTITAN_REPOSITORY:-https://gitcode.com/GitHub_Trending/to/torchtitan.git}"

_torchtitan_revision() {
    if [[ -n "${TORCHTITAN_COMMIT:-}" ]]; then
        printf '%s\n' "${TORCHTITAN_COMMIT}"
        return
    fi
    local requirements_file="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/requirements.txt}"
    local line requirement revision="" count=0
    while IFS= read -r line || [[ -n "$line" ]]; do
        requirement="${line//[[:space:]]/}"
        if [[ "$requirement" =~ ^torchtitan==([0-9][0-9A-Za-z.+-]*)$ ]]; then
            revision="v${BASH_REMATCH[1]}"
            count=$((count + 1))
        elif [[ "$requirement" =~ ^torchtitan@git\+.+@([[:xdigit:]]{40})$ ]]; then
            revision="${BASH_REMATCH[1]}"
            count=$((count + 1))
        fi
    done < "$requirements_file"
    if [[ "$count" != 1 ]]; then
        echo "Expected exactly one TorchTitan release or full Git SHA requirement in ${requirements_file}." >&2
        return 1
    fi
    printf '%s\n' "$revision"
}

_setup_torchtitan() {
    local target_dir="${1:-/tmp/torchtitan}"
    local revision repository
    revision="$(_torchtitan_revision)" || return
    repository="${TORCHTITAN_REPO:-${TORCHTITAN_REPOSITORY}}"

    # Workflows may run from the target branch while sourcing this PR's script.
    # Let subsequent pip subprocesses fetch the pinned remat SHA from GitCode.
    local git_config_index="${GIT_CONFIG_COUNT:-0}"
    export "GIT_CONFIG_KEY_${git_config_index}=url.https://gitcode.com/hitwdy/remat.git.insteadOf"
    export "GIT_CONFIG_VALUE_${git_config_index}=https://github.com/meta-pytorch/remat.git"
    export GIT_CONFIG_COUNT="$((git_config_index + 1))"

    echo "Preparing torchtitan at ${revision}..."
    if [[ ! -e "$target_dir/.git" ]]; then
        git clone --filter=blob:none --no-checkout "$repository" "$target_dir" || return
    fi

    # Mirrors may reject fetch-by-SHA while retaining the object in branch history.
    if ! git -C "$target_dir" cat-file -e "${revision}^{commit}" 2>/dev/null; then
        git -C "$target_dir" fetch --filter=blob:none origin \
            '+refs/heads/*:refs/remotes/origin/*' 'refs/tags/*:refs/tags/*' || return
        if ! git -C "$target_dir" cat-file -e "${revision}^{commit}" 2>/dev/null; then
            git -C "$target_dir" fetch --depth 1 origin "$revision" || return
        fi
    fi
    git -C "$target_dir" checkout --detach --quiet "$revision" || return
    git -C "$target_dir" rev-parse HEAD
}

_setup_npu_test_env() {
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
    export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
    export CXXFLAGS="${CXXFLAGS:-} -std=c++20"
    # Parallel model cases share the runner's process limit.
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

    OUTPUT_DIR="${OUTPUT_DIR:-${PWD}/test_reports/smoke}"
    export PYTHON_BIN="${PYTHON_BIN:-python3.12}"
    export MODULE="${MODULE:-torchtitan_npu_recipes.tests.models.deepseek_v4}"
    export CONFIG="${CONFIG:-deepseek_v4_debugmodel}"
    export NGPU="${NGPU:-4}" LOG_RANK="${LOG_RANK:-0}"
    # Qwen resolves its fixtures from the image's TORCHTITAN_DIR.
    export -n TORCHTITAN_REPO
}
