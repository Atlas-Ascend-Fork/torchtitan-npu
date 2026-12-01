#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This source code is licensed under the BSD-style license found in LICENSE.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
patch="$root/torchtitan_npu/patches/torchft/torchft-0.2.0-lighthouse-preemption.patch"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

if ! command -v cargo >/dev/null 2>&1; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
if ! command -v cargo >/dev/null 2>&1; then
    echo "Cargo not found; installing Rust with rustup."
    if ! command -v curl >/dev/null 2>&1; then
        echo "Installing Rust requires curl; install it in the CI image first." >&2
        exit 1
    fi
    export CARGO_HOME="$work/cargo"
    export RUSTUP_HOME="$work/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 https://sh.rustup.rs -o "$work/rustup-init.sh"
    sh "$work/rustup-init.sh" -y --profile minimal --default-toolchain 1.99.1 --no-modify-path
fi
cargo --version

if [[ -n "${PROTOC:-}" ]]; then
    if ! command -v "$PROTOC" >/dev/null 2>&1; then
        echo "PROTOC does not point to an executable: $PROTOC" >&2
        exit 1
    fi
fi

printf 'syntax = "proto3";\nimport "google/protobuf/timestamp.proto";\nmessage Probe { google.protobuf.Timestamp time = 1; }\n' > "$work/protobuf-check.proto"
check_protobuf() {
    local includes=(-I "$work")
    if [[ -n "${PROTOC_INCLUDE:-}" ]]; then
        includes+=(-I "$PROTOC_INCLUDE")
    fi
    "${PROTOC:-protoc}" "${includes[@]}" --descriptor_set_out="$work/protobuf-check.pb" "$work/protobuf-check.proto"
}
if ! check_protobuf; then
    if ! command -v apt-get >/dev/null 2>&1 || [[ "$EUID" -ne 0 ]]; then
        echo "Protobuf compiler and standard definitions are required. Install protobuf-compiler and libprotobuf-dev, or set PROTOC and PROTOC_INCLUDE." >&2
        exit 1
    fi
    echo "Protobuf compiler or standard definitions missing; installing protobuf-compiler and libprotobuf-dev."
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends protobuf-compiler libprotobuf-dev
    export PROTOC_INCLUDE="${PROTOC_INCLUDE:-/usr/include}"
    check_protobuf
fi
"${PROTOC:-protoc}" --version

if [[ -n "${TORCHFT_SDIST:-}" ]]; then
    archive=$(realpath "$TORCHFT_SDIST")
else
    archive="$work/torchft.tar.gz"
    curl -fsSL --retry 3 https://files.pythonhosted.org/packages/source/t/torchft/torchft-0.2.0.tar.gz -o "$archive"
fi
printf '%s  %s\n' 542e17910039735d6686517f98ed49686ba23fc4283b15cf1d984a251eb1546a "$archive" | sha256sum -c -
mkdir "$work/src"
tar -xzf "$archive" --strip-components=1 -C "$work/src"
cd "$work/src"
git init -q
git apply --check "$patch"
git apply "$patch"
cargo test --release --lib
