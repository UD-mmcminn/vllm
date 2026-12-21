# Flash Next on DGX-2 (experimental)

`VLLM_FLASH_NEXT_SM70=1` enables this fork's dedicated build for the original,
unquantized Qwen3.8-Flash-Next checkpoint on V100 GPUs. The default is disabled;
normal CUDA, ROCm and CPU builds retain their existing targets.

The build uses FP16 model weights and FP32 accumulation where required. It
does not enable native BF16, FP8, FP4 or quantized-model support on Volta.
Compilation and CPU import checks are preparation for GPU validation, not
evidence of correct model execution or useful serving throughput.

## Build from source

Use a separate Python 3.12 virtual environment and an installed CUDA 12.x
toolkit. CUDA 12.9 with PyTorch 2.14.0+cu126 is the initial toolchain. CUDA 13
cannot compile SM70 device code. The PyTorch wheel must itself contain SM70
kernels; selecting a newer CUDA wheel is not sufficient.

Use Python with development headers (`Python.h`). A uv-managed interpreter
includes them; the system interpreter on the initial machine did not.

```bash
uv python install 3.12
uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.14.0+cu126' 'torchvision==0.29.0+cu126'
uv pip install --python .venv/bin/python \
  -r requirements/build/cuda.txt -r requirements/common.txt
```

TorchVision is imported by the shared Qwen-VL model module even for text-only
use. Keep the research environment and downloaded checkpoint unchanged.
Do not use `VLLM_USE_PRECOMPILED`: upstream release wheels omit this build.

From the checkout containing the dedicated `.venv`:

```bash
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_TARGET_DEVICE=cuda
export VLLM_FLASH_NEXT_SM70=1
export TORCH_CUDA_ARCH_LIST=7.0
export CUDA_VISIBLE_DEVICES=''
export VLLM_BUILD_DIR="$PWD/build-sm70"
export MAX_JOBS=8
export NVCC_THREADS=1
uv pip install --python .venv/bin/python -e . --no-build-isolation --no-deps
```

`CUDA_VISIBLE_DEVICES=''` keeps the build independent of visible GPUs. GPU
execution is a separate validation stage. `MAX_JOBS` may be reduced if host
memory is constrained. `VLLM_BUILD_DIR` retains CMake/Ninja objects across
editable installations; its default is setuptools' temporary build directory.
Use a separate directory after changing the toolkit, PyTorch or architecture.
This mode omits the Rust frontend unless `VLLM_REQUIRE_RUST_FRONTEND=1` is
explicitly requested; the Python OpenAI server does not require it.

For the incremental workflow, configure CMake with the same environment plus
`-DVLLM_FLASH_NEXT_SM70=ON`, the absolute `.venv/bin/python` as
`VLLM_PYTHON_EXECUTABLE`, and the checkout as `CMAKE_INSTALL_PREFIX`.
See [Incremental Compilation](../contributing/incremental_build.md).

After preparing the environment, `bash tools/build_flash_next_sm70.sh`
performs the dedicated build with GPUs hidden. It keeps Ninja objects under
`build/sm70`, or `VLLM_BUILD_DIR` when supplied. `SM70_UV` can select a uv binary
outside `PATH`.

## Included targets and scope

The dedicated build produces `spinloop`, `fs_io_C`, `cumem_allocator`,
`_C_stable_libtorch` and `_moe_C_stable_libtorch`. Its explicit source lists keep
the full-precision normalization, activation, rotary, embedding, cache, sampler,
MoE routing and alignment operators needed by this model. Separate binding
units register these operators without referencing omitted kernels.

The build skips CUTLASS, FlashAttention, FlashMLA, FlashKDA, DeepGEMM,
DeepSelect, quantized GEMM targets, and vendored Triton expert kernels. The
regular Triton package supplied with PyTorch is still used by the model's
Python kernels. CUTLASS capability queries return false. Other omitted
operators have no registered implementation and cannot silently execute a
different numerical path.

This is a model-specific experimental build, rather than general vLLM V100
support. The runtime port must select compatible FP16 QSA, indexer, HC, GDN
and expert paths, disable unsupported compilation/fusion paths, and use NCCL
for the first distributed baseline. Serving uses the existing local checkpoint;
no model download is part of the build.

The installed NCCL 2.29.3 lacks the optional communicator suspend/resume APIs.
The wrapper tolerates those missing symbols; guarded suspension calls remain
inactive, and ordinary collectives use the direct `PYNCCL` backend. Required
collective symbols still fail loading if absent. Startup should report
`Using ['PYNCCL'] all-reduce backends`, rather than an empty backend list that
falls through to PyTorch NCCL. The real-library CPU regression is
`tests/distributed/test_pynccl.py::test_nccl_library_loads_with_optional_suspend_resume_symbols`.

The restricted build omits the native custom-allreduce operators. Removing
`--disable-custom-all-reduce` alone does not enable them. Ordinary NCCL can use
the DGX-2 NVLink/NVSwitch paths; transport diagnostics confirm `P2P/CUMEM`.
For a bounded graph-latency comparison on an idle node, use:

```bash
VLLM_FLASH_NEXT_SM70=1 OMP_NUM_THREADS=1 \
  .venv/bin/torchrun --standalone --nproc-per-node=16 \
  benchmarks/kernels/benchmark_flash_next_sm70_collectives.py \
  --backend pynccl --output /tmp/flash-next-pynccl.json
```

Repeat with `--backend torch` for the fallback. These are isolated collective
latencies with all disjoint groups active, not model speedups or peak fabric
bandwidth. Vanilla TP16/PP1 is unsupported: 24 QSA query heads do not divide by
16, and the native down-expert kernel requires alignment work for width 40.

GPU validation must cover operator agreement, finite prefill/decode outputs,
independent request/cache state, and batch sizes 1, 4 and 16 before collecting
research cases. Compare tensor/pipeline layouts on the DGX-2 instead of
assuming another V100 system's communication tuning applies to NVSwitch.

## GPU validation after the build

The following commands execute kernels on one GPU, with synthetic inputs and
no checkpoint loading. Run them separately from the build:

```bash
export VLLM_FLASH_NEXT_SM70=1
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python tools/smoke_flash_next_sm70.py
```

The component check covers native normalization/activation/routing, FP16 MoE
at batches 1/4/16, and pinned CPU PLE lookup. `--checks core`, `--checks moe`
and `--checks ple` run each part separately.

The existing QSA/HC tests now include FP16 cases. Their shared fixtures need
`pytest`, `tblib`, `pytest-mock` and `pytest-timeout` in addition to the runtime:

```bash
.venv/bin/python -m pytest \
  tests/models/qwen4_exp/test_hc_ops.py \
  tests/models/qwen4_exp/test_qsa_prepare.py \
  tests/models/qwen4_exp/test_qsa_reference.py \
  -k fp16 -v
```

Exercise convolution and GDN state separately with small synthetic requests:

```bash
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
.venv/bin/python tools/smoke_flash_next_sm70.py --checks conv gdn
```

These checks cover FP16 prefill/decode, FP32 GDN recurrent state, mixed lengths,
request reordering, and unchanged unused cache slots. First use includes Triton
compilation and autotuning. The default component selection remains core, MoE
and PLE.

After the single-GPU checks, make all 16 GPUs visible for the communication
check:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
.venv/bin/torchrun --standalone --nproc-per-node=16 \
  tools/smoke_dgx2_collectives.py --pp-send-recv
```

This checks ordinary NCCL FP16/FP32 reductions across all ranks and the TP4/PP4
and TP8/PP2 groups, plus adjacent pipeline-stage transfers. It checks small
payload correctness, not bandwidth or physical NVSwitch health. The process
group timeout defaults to 60 seconds and can be set with `--timeout-seconds`.

Full-model validation follows these component checks. Initially select
`--language-model-only --dtype half --enforce-eager --kv-cache-dtype auto`
and `--mamba-ssm-cache-dtype float32`, leave the indexer cache dtype at `auto`,
and use the existing CPU Engram/PLE offload. The dedicated mode retains FP32
router projection as well as FP32 softmax/recurrent accumulation. Confirm the
CPU table's sharding and per-rank memory when choosing TP4/PP4 or TP8/PP2.

The NVIDIA HC loader generates zero-filled alignment padding on each load.
That physical slice is absent from the checkpoint; learned down/injection
shards remain subject to the normal strict checkpoint-completeness checks.

For an initial TP4/PP4 server load, keep the context and sequence limits small:

```bash
export VLLM_FLASH_NEXT_SM70=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
.venv/bin/vllm serve /absolute/path/to/local/checkpoint \
  --served-model-name flash-next --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --distributed-executor-backend mp --language-model-only \
  --dtype half --enforce-eager --kv-cache-dtype auto \
  --mamba-ssm-cache-dtype float32 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --disable-custom-all-reduce \
  --disable-prefix-caching --disable-chunked-prefill \
  --max-model-len 1024 --max-num-batched-tokens 1024 --max-num-seqs 4 \
  --gpu-memory-utilization 0.85 --seed 0
```

`VLLM_USE_FLASHINFER_SAMPLER=0` selects the native top-k/top-p and Gumbel
sampling path. This is required because FlashInfer is omitted from the SM70
environment; the default sampler probe imports its attention backend before
checking package availability.

Successful synthetic checks do not establish full-model loading or generation.
Confirm startup, memory use, repeated generation and request isolation before
expanding these limits or using outputs for research case collection.

## Model-specific serving and performance checks

The fork includes a launcher for this checkpoint and the 16-GPU DGX-2:

```bash
export FLASH_NEXT_MODEL=/absolute/path/to/the/existing/checkpoint
bash tools/serve_flash_next_dgx2.sh
```

It binds to `0.0.0.0:8000` and serves `flash-next` with TP8/PP2. The defaults
are 32 scheduled sequences, a 262,144-token limit per request including output,
2,048 batched tokens per iteration and a 1,024-token long prefill threshold.
The cache is shared. Fitting 32 full-length requests at once is not guaranteed.
`FLASH_NEXT_TP`, `FLASH_NEXT_PP`, `FLASH_NEXT_MAX_SEQS`, `FLASH_NEXT_MAX_MODEL_LEN`,
`FLASH_NEXT_MAX_BATCHED_TOKENS` and `FLASH_NEXT_LONG_PREFILL_TOKENS` control these
settings. The launcher respects GPU visibility inherited from the calling
environment. Use `DGX2_VISIBLE_DEVICES` to explicitly reorder GPUs if needed.
Keep the instrumented PyTorch runtime for activation capture and intervention
experiments.

### Dedicated container for llm-d

Use one combined prefill and decode server on one DGX-2. The image exposes
the OpenAI API, `/health` and `/metrics` on port 8000. It uses the same launcher
and Qwen tool and reasoning parsers as the host. This configuration leaves
prefix caching disabled and does not use NIXL, UCX or cross-pod KV transfer.
The V100 falls outside [llm-d's tested hardware list](https://github.com/llm-d/llm-d/blob/main/docs/infrastructure/README.md).

Build with BuildKit on a Linux amd64 builder from the root of this fork.
Include the local SM70 kernel changes. The build context excludes host
environments and binaries. Building requires network access for image and
package downloads and works without a GPU or a model mount.

```bash
export IMAGE=flash-next-dgx2:sm70
docker build --platform linux/amd64 -f docker/Dockerfile.flash-next-dgx2 -t "$IMAGE" .
docker run --rm --entrypoint ptxas "$IMAGE" --version
```

The build checks both native extensions for SM70 machine code, imports the
model and runs the vLLM CLI with a temporary CUDA driver stub. At runtime
the NVIDIA container runtime supplies the real driver. The CUDA toolkit
compiler stays in the build stage. The final image keeps CUDA 12.9 ptxas,
the pinned cu126 PyTorch libraries and the host compiler for Triton.

For a standalone smoke test on an **idle DGX-2**, use the path on the Docker
host. Mount the entire Hugging Face model directory so snapshot symlinks can
reach `blobs/`. The container runs as UID 10001 and needs read and traversal
access. A standalone checkpoint with real files can instead be mounted at
`/models/flash-next` with the default `FLASH_NEXT_MODEL`.

```bash
MODEL_REPO="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next"
docker run --rm --gpus all --shm-size=16g --ulimit memlock=-1:-1 \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$MODEL_REPO,dst=/models/flash-next,readonly" \
  -e FLASH_NEXT_MODEL=/models/flash-next/snapshots/de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  "$IMAGE"
```

After startup, check the direct backend from a second terminal or over a
local port forward. Verify the model ID, the three routing metrics and an
answer of 4.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)\{'
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"What is 2 + 2? Reply with just the answer."}],"temperature":0,"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}'
```

For llm-d, publish an immutable image tag to your own registry and edit
`examples/deployment/flash-next-dgx2.yaml`. Set the image, node hostname,
checkpoint PVC and snapshot path. Match the pod labels and target port to
the [InferencePool selector](https://github.com/llm-d/llm-d/blob/main/docs/architecture/model-servers/vllm.md)
in the same namespace. The example supplies only the backend. Keep it internal
and use your gateway for access control. Test the same chat request through
the gateway once the backend is ready.

The example requests 16 GPUs, 16 CPU cores and 256 GiB of host RAM with a
512 GiB memory limit. These are starting values. Allow for the approximately
95 GiB CPU embedding table, weight loading, shared memory and page cache.
Free all 16 GPUs before scheduling the pod. Recreate updates incur downtime.
The startup probe allows 30 minutes for weight loading and graph capture.

Leave the image entrypoint in place. Extra `args` are passed through to
vLLM. An optional first positional path overrides `FLASH_NEXT_MODEL`.
Overriding `command` with `["vllm", "serve"]` bypasses the DGX-2 profile
and requires supplying the full serving arguments yourself.

Native FP16 expert GEMMs accumulate in FP32. Sparse small batches use a
vectorized GEMV path; larger expert groups use Volta WMMA. Selection follows
measurements on the actual TP4/TP8 matrix shapes. These paths retain routing,
activation and FP16 intermediate tensor boundaries. Set
`VLLM_FLASH_NEXT_SM70_NATIVE_MOE=0` to compare the previous Triton expert path.

The native operator accepts absent routing weights for the unweighted gate/up
stage. Weighted operations still require contiguous FP32 routing weights on the
input device. The real modular expert caller is tested through both native
stages, so correct numerical output alone cannot hide a fallback to Triton.
Earlier profiling found that an unconditional routing-weight check had left
gate/up on Triton; the optional-weight interface corrects that integration gap.

Decode graph capture is enabled for request counts 1/2/4/8/16, with eager
prefill and compilation mode 0. `FLASH_NEXT_CUDA_GRAPHS=0` selects eager
execution instead. Torch compile/Inductor remains disabled. TP4/PP4 graph replay
improved single-request throughput but reduced aggregate throughput at
concurrency 16; TP8/PP2 improves both in the measured workload.

Earlier port measurements on the DGX-2, before the direct-NCCL compatibility
fix, gave the following sixteen-request counting benchmark:

| Concurrent requests | Original TP4/PP4, Triton experts, eager | Selected TP8/PP2, native experts, decode graphs |
| --- | ---: | ---: |
| 1 | Not measured with the sixteen-prompt fixture | 45.93 output tokens/s |
| 4 | 24.48 output tokens/s | 79.88 output tokens/s |
| 8 | 44.88 output tokens/s | 133.44 output tokens/s |
| 16 | 69.11 output tokens/s | 223.81 output tokens/s |

Each arm uses the same sixteen prompts and generates 1024 output tokens.
All requests pass the counting-prefix and length checks. At concurrency 1,
mean first-token latency is 237 ms and mean time per subsequent output token
is 18.35 ms. At concurrency 16 these are 837 ms and 58.72 ms. These are
single-run performance measurements, not a broad model-quality evaluation or
maximum sustainable throughput claim. All nine mixed-length API checks also
pass on TP8/PP2, including 753-token inputs, normal EOS and repeated requests.
The complete counting responses also match between the original and selected
configurations at matched concurrency, and across all final concurrency levels.

To isolate the optional-weight dispatch fix, a fresh pre-fix sweep measured
33.92 output tokens/s at concurrency 1 and 140.21 at concurrency 16. The
post-fix results above improve those by 35.4% and 59.6%. A second post-fix C16
run gives 222.41 output tokens/s, within 0.63% of the first. All 80 post-fix
measured responses have identical complete text to the fresh baseline. Pipeline
batch composition affects throughput, so use the fresh baseline when assessing
this fix rather than the older C16 measurement of 111.19 output tokens/s.

A later matched layout comparison uses the current native experts and decode
graphs on both layouts, with the repaired direct `PYNCCL` backend:

| Layout | C1 output tokens/s | C16 output tokens/s | C16 repeat |
| --- | ---: | ---: | ---: |
| TP4/PP4 | 47.05 | 132.65 | 132.90 |
| TP8/PP2 | 46.79 | 213.09 | 224.01 |

TP8/PP2 remains the default for batched case collection. Both layouts pass
nine mixed-length checks each; all measured counting responses match in full.
A fresh old-backend TP8 baseline gives 45.65/213.40 at C1/C16. The C16 variation
does not establish a full-model throughput gain from the wrapper fix, despite
lower isolated collective latency. TP16/PP1 is not a supported shortcut to
removing pipeline stages. Expert parallelism with attention TP8 is a separate,
untested placement experiment.

First TP8/PP2 startup spent 474 seconds in GDN tuning and graph preparation
after loading weights. Cached compilation should reduce subsequent startup
work; cold-start time is separate from these warm request measurements.

The SM70 mode parks waiting message-queue readers and rechecks active queues
at most every millisecond. This avoids consuming a CPU per idle worker while
recovering dropped PUB notifications promptly. In the tested container the
CPU quota is only 16 cores despite 96 visible logical CPUs. The mixed-response
check uses 50.4 CPU-seconds instead of 116.8, without observed CPU throttling.
`VLLM_FLASH_NEXT_SM70_QUEUE_SPIN_US=1000000` restores the original one-second
busy period for comparisons.

Use the native streaming benchmark with the included sixteen counting prompts:

```bash
uv pip install --python .venv/bin/python pandas
bash tools/benchmark_flash_next_dgx2.sh 1 4 8 16
```

Each arm generates 64 tokens per request, with warmups and identical inputs.
Detailed results include aggregate output throughput, first-token latency,
per-token latency and generated text. `FLASH_NEXT_RESULTS_DIR` selects the
parent report directory; the default is the temporary directory. These benign
performance fixtures are separate from the behavior research corpus.

Native expert correctness checks include both TP4 and TP8 matrix shapes:

```bash
VLLM_FLASH_NEXT_SM70=1 CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python -m pytest tests/kernels/moe/test_flash_next_sm70.py -v
```

All 29 cases pass, covering batches 1/4/16, prefill sizes 53/201/513,
unrounded routing buffers and 16/64-row expert groups. Four cases exercise
the actual modular caller at TP8 shard dimensions and batches 1/7/9/16,
asserting both native stages and numerical agreement. Weighted execution
rejects missing routing weights. Five selected cases also pass CUDA memory
checking with zero errors. Full-model generations and concurrent requests
must still be checked after runtime or layout changes.

## Current limitations

The original SM70 Triton matrix profiles emit scalar FP32 FMA instructions.
The native MoE path now contains HMMA Tensor Core instructions; GDN and other
Triton matrix kernels remain candidates for further measurement.
Startup and a nine-request generation check pass with
`CUDA_LAUNCH_BLOCKING=1`. Normal asynchronous execution has failed at the first
request with index bounds assertions or illegal memory access, followed by
NCCL watchdog errors. Traces show that non-first pipeline stages switch away
from CUDA stream 0 after the pipeline handler has cached it. The handler now
initializes vLLM's dedicated execution stream before caching its producer and
consumer dependency. After this correction, the real single-rank stream
regression and 36 normal asynchronous API requests pass, including three
additional rounds with 753-token inputs and matching sequential/concurrent
content. Subsequent sixteen-request streaming benchmarks and native expert
checks pass. Broader model quality, long contexts and sustained memory behavior
remain to evaluate. Repeated Torch profiler sessions have also triggered a
host allocator abort, while ordinary unprofiled requests passed. Optional
model warmups must check device eligibility
before importing CUDA implementations; the MiniMax M3 helper defers its
CUTLASS-dependent imports until its CUDA/SM100 check passes.

SM70 launch-profile choices were informed by the
[1Cat source audit](https://github.com/1CatAI/1Cat-vLLM/tree/022349e475dfc205015a690d63fe3b1726f3cac3).
This port keeps upstream model/state code and does not import the donor's
four-rank communication implementation.
