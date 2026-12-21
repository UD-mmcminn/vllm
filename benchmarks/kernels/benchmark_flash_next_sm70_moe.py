# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Flash Next's TP4 expert GEMMs on a V100, with FP32 references."""

import json
import math
import os
from functools import partial

import torch

os.environ["VLLM_FLASH_NEXT_SM70_NATIVE_MOE"] = "0"

from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    get_default_config,
    invoke_fused_moe_triton_kernel,
)
from vllm.triton_utils import tl


def elapsed_ms(function):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 100


def main():
    assert torch.cuda.get_device_capability() == (7, 0)
    torch.manual_seed(70)
    results = []
    for phase, n, k in (("gate_up", 320, 2560), ("down", 2560, 160)):
        weight = torch.empty(512, n, k, dtype=torch.float16, device="cuda")
        weight.normal_().mul_(1 / math.sqrt(k))
        for batch in (1, 4, 16):
            topk = 10 if phase == "gate_up" else 1
            inputs = torch.randn(
                batch if topk == 10 else batch * 10,
                k,
                dtype=torch.float16,
                device="cuda",
            )
            route_weights, route_ids = torch.rand(batch, 512, device="cuda").topk(10)
            route_weights /= route_weights.sum(-1, keepdim=True)
            route_ids = route_ids.int()
            config = get_default_config(batch, 512, 160, 2560, 10, None)
            sorted_ids, experts, padded = _prepare_expert_assignment(
                route_ids,
                config,
                batch,
                10,
                512,
                None,
            )
            output = torch.empty(batch, 10, n, dtype=torch.float16, device="cuda")
            baseline = torch.empty_like(output)

            original = partial(
                invoke_fused_moe_triton_kernel,
                inputs,
                weight,
                baseline,
                None,
                None,
                route_weights,
                sorted_ids,
                experts,
                padded,
                topk == 1,
                topk,
                config,
                tl.float16,
                False,
                False,
                False,
                False,
                False,
            )
            wmma = partial(
                torch.ops._moe_C.flash_next_sm70_moe,
                inputs,
                weight,
                output,
                route_weights,
                sorted_ids,
                experts,
                padded,
                topk == 1,
                topk,
                config["BLOCK_SIZE_M"],
            )

            original()
            wmma()
            expected = torch.empty_like(output).view(-1, n)
            host_ids = route_ids.cpu().view(-1).tolist()
            for row, expert in enumerate(host_ids):
                value = torch.mv(weight[expert].float(), inputs[row // topk].float())
                if topk == 1:
                    value *= route_weights.view(-1)[row]
                expected[row] = value.half()
            expected = expected.view_as(output)
            torch.testing.assert_close(output, expected, rtol=1e-3, atol=2e-4)
            torch.testing.assert_close(baseline, expected, rtol=1e-3, atol=2e-4)
            wmma_error = (output - expected).abs().max().item()
            gemv = partial(wmma, True)
            gemv()
            torch.testing.assert_close(output, expected, rtol=1e-3, atol=2e-4)
            result = {
                "phase": phase,
                "batch": batch,
                "sorted": sorted_ids is not None,
                "wmma_max_abs_error": wmma_error,
                "gemv_max_abs_error": (output - expected).abs().max().item(),
                "triton_ms": elapsed_ms(original),
                "wmma_ms": elapsed_ms(wmma),
                "gemv_ms": elapsed_ms(gemv),
            }
            result["speedup"] = result["triton_ms"] / result["wmma_ms"]
            results.append(result)
            print(json.dumps(result), flush=True)
        del weight
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
