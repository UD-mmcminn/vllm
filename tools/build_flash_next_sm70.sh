#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ! -x .venv/bin/python ]]; then
    echo 'Create the isolated .venv and install the documented dependencies first.' >&2
    exit 1
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
export VLLM_TARGET_DEVICE=cuda
export VLLM_FLASH_NEXT_SM70=1
export TORCH_CUDA_ARCH_LIST=7.0
export MAX_JOBS="${MAX_JOBS:-4}"
export NVCC_THREADS="${NVCC_THREADS:-1}"
export VLLM_BUILD_DIR="${VLLM_BUILD_DIR:-$PWD/build/sm70}"
export VLLM_REQUIRE_RUST_FRONTEND=0

exec "${SM70_UV:-uv}" pip install --python .venv/bin/python \
    --no-build-isolation --no-deps -e .
