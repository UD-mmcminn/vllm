# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-graph all-reduce comparison on an otherwise idle 16-GPU DGX-2.

Run with torchrun --standalone --nproc-per-node=16, select --backend torch or
pynccl, and pass --output for the JSON measurements. No checkpoint is loaded.
"""

import argparse
import gc
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("pynccl", "torch"), default="pynccl")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 16
    torch.set_num_threads(1)
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    device = torch.device("cuda", local_rank)
    records = []
    groups = []
    comms = []
    try:
        for width in (4, 8, 16):
            owned = None
            for first in range(0, 16, width):
                ranks = list(range(first, first + width))
                group = dist.new_group(
                    ranks, backend="gloo" if args.backend == "pynccl" else "nccl"
                )
                if rank in ranks:
                    owned = (group, ranks)
                    groups.append(group)
            group, ranks = owned
            comm = None
            if args.backend == "pynccl":
                comm = PyNcclCommunicator(group, device)
                assert comm.available and not comm.disabled
                comms.append(comm)
            for tokens in (1, 6, 10, 199, 1005):
                source = torch.full(
                    (tokens, 2560), rank + 1, device=device, dtype=torch.float16
                )
                result = torch.empty_like(source)

                def reduce(comm=comm, source=source, result=result, group=group):
                    if args.backend == "pynccl":
                        comm.all_reduce(
                            source, result, stream=torch.cuda.current_stream()
                        )
                    else:
                        result.copy_(source)
                        dist.all_reduce(result, group=group)

                for _ in range(8):
                    reduce()
                torch.cuda.synchronize()
                expected = sum(r + 1 for r in ranks)
                assert torch.all(result == expected).item()
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(32):
                        reduce()
                torch.cuda.synchronize()
                result.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.all(result == expected).item()
                samples = []
                for _ in range(5):
                    dist.barrier()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(12):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / (32 * 12))
                assert torch.all(result == expected).item()
                records.append(
                    {
                        "rank": rank,
                        "group_ranks": ranks,
                        "width": width,
                        "tokens": tokens,
                        "payload_bytes": source.numel() * 2,
                        "median_us": statistics.median(samples),
                        "samples_us": samples,
                        "correct": True,
                    }
                )
                del graph, stream, source, result, reduce
                gc.collect()
            dist.barrier()
        all_records = [None] * 16
        dist.all_gather_object(all_records, records)
        if rank == 0:
            flat = [row for rows in all_records for row in rows]
            summary = []
            for width in (4, 8, 16):
                for tokens in (1, 6, 10, 199, 1005):
                    selected = [
                        row
                        for row in flat
                        if row["width"] == width and row["tokens"] == tokens
                    ]
                    summary.append(
                        {
                            "width": width,
                            "tokens": tokens,
                            "payload_bytes": selected[0]["payload_bytes"],
                            "median_rank_us": statistics.median(
                                row["median_us"] for row in selected
                            ),
                            "max_rank_us": max(row["median_us"] for row in selected),
                        }
                    )
            args.output.write_text(
                json.dumps(
                    {
                        "backend": args.backend,
                        "dtype": "float16",
                        "timing": (
                            "CUDA events; 32 all-reduces/graph, "
                            "12 replays/sample, 5 samples"
                        ),
                        "groups": "All disjoint contiguous groups active concurrently",
                        "protocol": "No concurrent serving requests during measurement",
                        "limitations": (
                            "Isolated collective latency, not model critical path "
                            "or peak fabric bandwidth"
                        ),
                        "summary": summary,
                        "ranks": flat,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(summary, indent=2), flush=True)
        dist.barrier()
    finally:
        torch.cuda.synchronize()
        for comm in comms:
            comm.destroy()
        for group in reversed(groups):
            dist.destroy_process_group(group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
