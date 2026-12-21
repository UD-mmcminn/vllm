#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES=''
export VLLM_FLASH_NEXT_SM70=1 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
model_path="${FLASH_NEXT_MODEL:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next/snapshots/de4b8e4d43b917e7706784d8bb445c9af86a3540}"
if (( $# == 0 )); then
    set -- 1 4 8 16
fi
result_parent="${FLASH_NEXT_RESULTS_DIR:-${TMPDIR:-/tmp}}"
mkdir -p "$result_parent"
result_dir=$(mktemp -d "$result_parent/flash-next-sm70-XXXXXX")
printf 'Benchmark reports: %s\n' "$result_dir"

for concurrency in "$@"; do
    printf '\nConcurrency %s: sixteen requests, 64 output tokens each\n' "$concurrency"
    timeout --signal=INT --kill-after=10s 300s .venv/bin/vllm bench serve \
        --backend openai-chat \
        --base-url "http://127.0.0.1:${FLASH_NEXT_PORT:-8000}" \
        --endpoint /v1/chat/completions \
        --model flash-next --served-model-name flash-next \
        --tokenizer "$model_path" \
        --dataset-name custom \
        --dataset-path "$PWD/benchmarks/datasets/flash_next_sm70_counting.jsonl" \
        --custom-output-len 64 --num-prompts 16 --disable-shuffle \
        --seed 0 --request-rate inf --max-concurrency "$concurrency" \
        --num-warmups "$concurrency" --ready-check-timeout-sec 0 \
        --temperature 0 --ignore-eos \
        --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50 \
        --disable-tqdm --save-result --save-detailed \
        --result-dir "$result_dir" --result-filename "c${concurrency}.json" \
        2>&1 | tee "$result_dir/c${concurrency}.log"

    .venv/bin/python - "$result_dir/c${concurrency}.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
assert report['completed'] == 16 and report['failed'] == 0, 'Incomplete benchmark'
assert report['output_lens'] == [64] * 16, 'Unexpected output lengths'
assert report['total_output_tokens'] == 1024, 'Unexpected total output'
assert not any(report['errors']), 'Request errors'
for index, response in enumerate(report['generated_texts']):
    first = 100 * index + 1
    expected = ', '.join(str(value) for value in range(first, first + 5))
    assert response.startswith(expected), f'Incorrect counting response {index}'
print('Verified sixteen counting responses and 1024 generated tokens.')
PY
done

printf '\nComparison completed. Reports: %s\n' "$result_dir"
