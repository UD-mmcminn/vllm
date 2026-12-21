# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated HC fusion probe using cached weights and real unfused HC helpers."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm.models.qwen4_exp.nvidia.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
)


def timed(function, graph):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            function()
        function = capture.replay
    values = []
    for _ in range(3):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            function()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 10)
    return sorted(values)[1]


def errors(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    return {
        "max_abs": diff.max().item(),
        "rms": diff.square().mean().sqrt().item(),
        "exact_fraction": (actual == expected).float().mean().item(),
        "finite": bool(actual.isfinite().all()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (7, 0)
    torch.manual_seed(70)
    torch.set_num_threads(1)
    library = ctypes.CDLL(str(args.library.resolve()))
    signature = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    for function in (library.hc_down, library.hc_up, library.hc_up_wmma):
        function.argtypes = signature
        function.restype = ctypes.c_int
    prefix = "model.language_model.layers.0.attn_hyper_connection."
    names = [
        "hc_norm.weight",
        "input_mix_weight_down.weight",
        "block_inject_weight.weight",
        "input_mix_weight_up.weight",
    ]
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    weights = []
    for name in names:
        key = prefix + name
        with safe_open(args.model / index["weight_map"][key], framework="pt") as f:
            weights.append(f.get_tensor(key).to(device="cuda", dtype=torch.float16))
    norm, down, injection, up = weights
    merged = torch.cat([down, injection, torch.zeros_like(injection).repeat(3, 1)])
    assert merged.shape == (336, 10240) and up.shape == (10240, 320)
    results = []
    for batch in (1, 2, 4, 6, 8, 10, 16):
        x = grouped_gemma_rmsnorm(
            torch.randn(batch, 10240, device="cuda", dtype=torch.float16),
            norm,
            1e-6,
            4,
        )
        low = hc_silu(F.linear(x, merged)[:, :320], 4)
        fused_low = torch.empty_like(low)
        fused_inj = torch.empty(batch, 4, device="cuda", dtype=torch.float16)
        fused_mix = torch.empty(batch, 2560, device="cuda", dtype=torch.float16)
        wmma_mix = torch.empty_like(fused_mix)

        def baseline_down(x=x):
            projected = F.linear(x, merged)
            return hc_silu(projected[:, :320], 4), projected[:, 320:324]

        def candidate_down(x=x, fused_low=fused_low, fused_inj=fused_inj, batch=batch):
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = library.hc_down(
                x.data_ptr(),
                merged.data_ptr(),
                fused_low.data_ptr(),
                fused_inj.data_ptr(),
                batch,
                stream,
            )
            if code:
                raise RuntimeError(f"CUDA launch error {code}")

        def baseline_up(x=x, low=low):
            return hc_gate_mix(x, F.linear(low, up), 4)

        def candidate_up(low=low, x=x, fused_mix=fused_mix, batch=batch):
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = library.hc_up(
                low.data_ptr(),
                x.data_ptr(),
                up.data_ptr(),
                fused_mix.data_ptr(),
                batch,
                stream,
            )
            if code:
                raise RuntimeError(f"CUDA launch error {code}")

        def wmma_up(low=low, x=x, wmma_mix=wmma_mix, batch=batch):
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = library.hc_up_wmma(
                low.data_ptr(),
                x.data_ptr(),
                up.data_ptr(),
                wmma_mix.data_ptr(),
                batch,
                stream,
            )
            if code:
                raise RuntimeError(f"CUDA launch error {code}")

        candidate_down()
        candidate_up()
        wmma_up()
        expected_low, expected_inj = baseline_down()
        expected_mix = baseline_up()
        reference_low = hc_silu(F.linear(x.float(), merged.float()).half()[:, :320], 4)
        reference_mix = hc_gate_mix(x, F.linear(low.float(), up.float()).half(), 4)
        torch.cuda.synchronize()
        for function, output in (
            (candidate_down, fused_low),
            (candidate_up, fused_mix),
            (wmma_up, wmma_mix),
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                function()
            output.zero_()
            graph.replay()
            assert output.abs().sum().item() > 0, "Candidate graph was empty"
        entry = {
            "batch": batch,
            "down_vs_cublas": errors(fused_low, expected_low),
            "injection_vs_cublas": errors(fused_inj, expected_inj),
            "up_vs_cublas": errors(fused_mix, expected_mix),
            "up_wmma_vs_cublas": errors(wmma_mix, expected_mix),
            "down_vs_fp32_rounded_reference": errors(fused_low, reference_low),
            "up_vs_fp32_rounded_reference": errors(fused_mix, reference_mix),
            "up_wmma_vs_fp32_rounded_reference": errors(wmma_mix, reference_mix),
        }
        for graph in (False, True):
            kind = "graph_us" if graph else "eager_gpu_us"
            entry[kind] = {
                "down_baseline": timed(baseline_down, graph),
                "down_candidate": timed(candidate_down, graph),
                "up_baseline": timed(baseline_up, graph),
                "up_candidate": timed(candidate_up, graph),
                "up_wmma": timed(wmma_up, graph),
            }
        results.append(entry)
        print(json.dumps(entry), flush=True)
    report = {
        "weight_source": str(args.model),
        "weight_prefix": prefix,
        "activations": "seeded random normalized with actual checkpoint norm",
        "eager_note": "Python ctypes dispatch differs from a registered runtime op",
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
