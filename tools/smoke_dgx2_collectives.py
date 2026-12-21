# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small, checkpoint-free NCCL correctness checks on one 16-GPU node.

Run explicitly with:
  .venv/bin/torchrun --standalone --nproc-per-node=16 \
      tools/smoke_dgx2_collectives.py --pp-send-recv

Tests ordinary torch.distributed NCCL, not vLLM custom communicators. Tensor
payloads are below 128 KiB per rank; CUDA contexts and NCCL use extra memory.
This checks communication correctness, not bandwidth or NVSwitch health.
"""

import argparse
import json
import os
import sys
import time
from datetime import timedelta


def layout_ranks(tp_size, world_size=16):
    """Return contiguous TP groups and strided pipeline groups."""
    tp = [
        list(range(start, start + tp_size)) for start in range(0, world_size, tp_size)
    ]
    pp = [list(range(lane, world_size, tp_size)) for lane in range(tp_size)]
    return tp, pp


def run(args):
    if int(os.environ.get("WORLD_SIZE", "0")) != 16:
        raise ValueError("Run with torchrun --standalone --nproc-per-node=16")
    if int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 16:
        raise ValueError("This tool requires all 16 ranks on one node")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    import torch
    import torch.distributed as dist

    if not dist.is_nccl_available():
        raise RuntimeError("This Torch build has no NCCL support")
    if torch.cuda.device_count() < 16:
        raise RuntimeError("All 16 CUDA devices must be visible to each worker")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    timeout = timedelta(seconds=args.timeout_seconds)
    groups = []
    errors = []
    checked = 0
    initialized = False
    started = time.monotonic()

    def check_equal(actual, expected, label):
        nonlocal checked
        checked += 1
        if not torch.equal(actual.cpu(), expected):
            errors.append(label)

    def reduce_group(group, ranks, label):
        lanes = torch.arange(8192, dtype=torch.int64) % 8
        # All intermediate sums are small integers, exactly representable in
        # FP16/FP32 irrespective of the reduction tree.
        expected = lanes * len(ranks) + sum(r + 1 for r in ranks)
        for dtype in (torch.float16, torch.float32):
            payload = (lanes + rank + 1).to(device=device, dtype=dtype)
            dist.all_reduce(payload, op=dist.ReduceOp.SUM, group=group)
            check_equal(payload, expected.to(dtype), f"{label}:{dtype}")

    def pipeline_send_recv(group, ranks, label):
        lanes = torch.arange(32, dtype=torch.int64) % 8
        for sender, receiver in zip(ranks, ranks[1:]):
            if rank == sender:
                payload = (lanes + sender + 1).to(device=device, dtype=torch.float16)
                dist.send(payload, dst=receiver, group=group)
            elif rank == receiver:
                payload = torch.empty(32, device=device, dtype=torch.float16)
                dist.recv(payload, src=sender, group=group)
                check_equal(
                    payload,
                    (lanes + sender + 1).half(),
                    f"{label}:send_recv:{sender}->{receiver}",
                )

    try:
        if rank == 0:
            print(
                "Initializing ordinary NCCL on 16 GPUs...", file=sys.stderr, flush=True
            )
        dist.init_process_group(backend="nccl", timeout=timeout, device_id=device)
        initialized = True
        if rank == 0:
            print("Checking ordinary NCCL on 16 GPUs...", file=sys.stderr, flush=True)
        reduce_group(dist.group.WORLD, list(range(16)), "world")
        for tp_size in (4, 8):
            tp_ranks, pp_ranks = layout_ranks(tp_size)
            label = f"tp{tp_size}_pp{16 // tp_size}"
            if rank == 0:
                print(f"Checking {label}", file=sys.stderr, flush=True)
            dist.barrier()
            owned_tp = owned_pp = None
            # Every rank creates every group in identical order. Nonmembers
            # receive NON_GROUP_MEMBER and never execute that group's work.
            for kind, rank_lists in (("tp", tp_ranks), ("pp", pp_ranks)):
                for ranks in rank_lists:
                    group = dist.new_group(ranks, backend="nccl", timeout=timeout)
                    if rank in ranks:
                        groups.append(group)
                        if kind == "tp":
                            owned_tp = (group, ranks)
                        else:
                            owned_pp = (group, ranks)
            assert owned_tp is not None and owned_pp is not None
            reduce_group(*owned_tp, label + ":tp")
            dist.barrier()
            reduce_group(*owned_pp, label + ":pp")
            dist.barrier()
            if args.pp_send_recv:
                pipeline_send_recv(*owned_pp, label + ":pp")
                dist.barrier()
            if rank == 0:
                print(f"Checked {label}", file=sys.stderr, flush=True)

        local_result = {
            "rank": rank,
            "checks": checked,
            "errors": errors,
            "device": torch.cuda.get_device_name(local_rank),
            "capability": list(torch.cuda.get_device_capability(local_rank)),
        }
        results = [None] * 16
        dist.all_gather_object(results, local_result)
        passed = all(not result["errors"] for result in results)
        if rank == 0:
            report = {
                "passed": passed,
                "backend": "torch.distributed.nccl",
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "nccl": list(torch.cuda.nccl.version()),
                "world_size": 16,
                "layouts": ["tp4_pp4", "tp8_pp2"],
                "dtypes": ["float16", "float32"],
                "pp_send_recv": args.pp_send_recv,
                "checks_total": sum(result["checks"] for result in results),
                "checks_per_rank": [result["checks"] for result in results],
                "failures": [result for result in results if result["errors"]],
                "device_types": sorted({result["device"] for result in results}),
                "capabilities": sorted({tuple(r["capability"]) for r in results}),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "bandwidth_measured": False,
                "physical_topology_verified": False,
            }
            print(json.dumps(report, indent=2), flush=True)
        return 0 if passed else 1
    finally:
        if initialized:
            try:
                for group in reversed(groups):
                    dist.destroy_process_group(group)
            finally:
                dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pp-send-recv",
        action="store_true",
        help="Also check adjacent pipeline-stage FP16 send/receive",
    )
    parser.add_argument("--timeout-seconds", type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 300:
        parser.error("--timeout-seconds must be between 1 and 300")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
