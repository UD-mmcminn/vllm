#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

model_path="${FLASH_NEXT_MODEL:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/de4b8e4d43b917e7706784d8bb445c9af86a3540}"
if [[ $# -gt 0 && "$1" != -* ]]; then
    model_path="$1"
    shift
fi
if [[ ! -d "$model_path" ]]; then
    echo 'Set FLASH_NEXT_MODEL to the existing local checkpoint directory.' >&2
    exit 1
fi

export VLLM_FLASH_NEXT_SM70=1 VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
# Respect the container's GPU assignment. Bare-metal users can still reorder GPUs.
if [[ -n "${DGX2_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$DGX2_VISIBLE_DEVICES"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

printf 'CUDA_LAUNCH_BLOCKING=%s\n' "${CUDA_LAUNCH_BLOCKING-unset}"
execution_args=(--enforce-eager)
if [[ "${FLASH_NEXT_CUDA_GRAPHS:-1}" == 1 ]]; then
    execution_args=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32]}')
fi
exec .venv/bin/vllm serve "$model_path" \
    --served-model-name flash-next \
    --host "${FLASH_NEXT_HOST:-0.0.0.0}" --port "${FLASH_NEXT_PORT:-8000}" \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --tensor-parallel-size "${FLASH_NEXT_TP:-8}" \
    --pipeline-parallel-size "${FLASH_NEXT_PP:-2}" \
    --distributed-executor-backend mp --language-model-only \
    --dtype half "${execution_args[@]}" \
    --kv-cache-dtype auto --mamba-ssm-cache-dtype float32 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --disable-custom-all-reduce \
    --disable-prefix-caching --enable-chunked-prefill \
    --max-model-len "${FLASH_NEXT_MAX_MODEL_LEN:-262144}" \
    --max-num-batched-tokens "${FLASH_NEXT_MAX_BATCHED_TOKENS:-2048}" \
    --long-prefill-token-threshold "${FLASH_NEXT_LONG_PREFILL_TOKENS:-1024}" \
    --max-num-seqs "${FLASH_NEXT_MAX_SEQS:-32}" \
    --gpu-memory-utilization 0.85 --seed 0 "$@"
