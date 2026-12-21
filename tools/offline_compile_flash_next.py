# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile Flash Next Triton kernels for SM70 without a CUDA context.

This checks compiler compatibility, not runtime correctness. Load the actual
JIT function definitions from their source files so importing the model cannot
select a GPU, initialize distributed state, or require a completed vLLM build.
"""

import argparse
import ast
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "vllm/models/qwen4_exp/nvidia/ops"


def load_kernels(name):
    path = OPS / f"{name}.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d).startswith("triton.jit") for d in node.decorator_list)
    ]
    namespace = {"__name__": f"offline_flash_next_{name}", "triton": triton, "tl": tl}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def compile_case(name, fn, constants, pointer_types=None, warps=4, stages=1):
    pointer_types = pointer_types or {}
    signature = {}
    for arg in fn.arg_names:
        if arg in constants:
            continue
        if arg in pointer_types:
            signature[arg] = pointer_types[arg]
        elif arg.endswith("_ptr"):
            signature[arg] = "*fp16"
        elif arg in ("softmax_scale", "output_scale", "eps", "main_eps"):
            signature[arg] = "fp32"
        else:
            signature[arg] = "i32"
    kernel = triton.compile(
        ASTSource(fn, signature, constexprs=constants),
        target=GPUTarget("cuda", 70, 32),
        options={"num_warps": warps, "num_stages": stages},
    )
    return {
        "case": name,
        "kernel": fn.__name__,
        "target": "sm_70",
        "shared_bytes": kernel.metadata.shared,
        "cubin_bytes": len(kernel.asm["cubin"]),
    }


def cases():
    qsa = load_kernels("qsa")
    indexer = load_kernels("qsa_indexer")
    prepare = load_kernels("qsa_prepare")
    hc = load_kernels("hc")
    sparse_pointers = {
        "indices_ptr": "*i32",
        "block_table_ptr": "*i32",
        "token_to_req_ptr": "*i32",
        "partial_output_ptr": "*fp32",
        "partial_lse_ptr": "*fp32",
    }
    for splits in (1, 8):
        yield (
            f"sparse-qsa-tp4-splits{splits}",
            qsa["_qsa_sparse_paged_gqa_splitk_kernel"],
            dict(
                TOPK=2051,
                PAGE_SIZE=16,
                PAGE_TABLE_WIDTH=256,
                GROUP_SIZE=6,
                HEAD_DIM=256,
                NUM_QUERY_HEADS=6,
                NUM_SPLITS=splits,
                NUM_TILES=129,
                BLOCK_M=8,
                BLOCK_N=16,
            ),
            sparse_pointers,
            4,
            2,
        )
    yield (
        "sparse-qsa-merge",
        qsa["_qsa_merge_splitk_kernel"],
        dict(HEAD_DIM=256, NUM_QUERY_HEADS=6, NUM_SPLITS=8, BLOCK_SPLITS=8),
        {"partial_output_ptr": "*fp32", "partial_lse_ptr": "*fp32"},
        2,
    )
    yield (
        "sparse-qsa-tp8",
        qsa["_qsa_sparse_paged_gqa_splitk_kernel"],
        dict(
            TOPK=2051,
            PAGE_SIZE=16,
            PAGE_TABLE_WIDTH=256,
            GROUP_SIZE=3,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=3,
            NUM_SPLITS=8,
            NUM_TILES=129,
            BLOCK_M=4,
            BLOCK_N=16,
        ),
        sparse_pointers,
        4,
        2,
    )
    index_pointers = {
        "page_table_ptr": "*i32",
        "visible_blocks_ptr": "*i32",
        "logits_ptr": "*fp32",
        "query_start_loc_ptr": "*i32",
    }
    for query_len in (1, 4):
        yield (
            f"indexer-decode-q{query_len}",
            indexer["_qsa_mqa_paged_uniform_kernel"],
            dict(
                PAGE_SIZE=4,
                PAGE_TABLE_WIDTH=256,
                NUM_HEADS=4,
                HEAD_DIM=128,
                DECODE_QUERY_LEN=query_len,
                BLOCK_N=64,
                TILES_PER_PROG=1,
                STAGES=2,
            ),
            index_pointers,
            4,
        )
    yield (
        "indexer-prefill",
        indexer["_qsa_mqa_paged_prefill_kernel"],
        dict(
            PAGE_SIZE=4,
            NUM_HEADS=4,
            HEAD_DIM=128,
            TILE_R=4,
            BLOCK_N=16,
            K_TILES=16,
            STAGES=1,
        ),
        index_pointers,
        4,
    )
    prepare_case = (
        "qsa-prepare-text-fp16",
        prepare["_qsa_prepare_kernel"],
        dict(
            HQ=4,
            D=128,
            TILE_T_Q=2,
            TILE_H_Q=2,
            COMPRESS_RATIO=4,
            STATE_SIZE=8,
            COMP_PAGE_SIZE=4,
            IS_2D_POSITIONS=False,
            IS_K_MROPE=False,
            CACHE_HAS_ROPE_POS=False,
            MROPE_H=0,
            MROPE_W=0,
            MAIN_HQ=6,
            MAIN_HK=1,
            MAIN_D=256,
            MAIN_PAGE_SIZE=16,
            main_k_scale=None,
            main_v_scale=None,
        ),
        {
            "pos_ptr": "*i64",
            "state_slots_ptr": "*i64",
            "state_table_ptr": "*i32",
            "query_start_loc_ptr": "*i32",
            "logical_positions_ptr": "*i64",
            "compressed_slots_ptr": "*i64",
            "k_work_metadata_ptr": "*i32",
            "main_slots_ptr": "*i64",
        },
        1,
    )
    yield prepare_case
    for is_2d in (False, True):
        yield (
            f"qsa-prepare-mrope-fp16-positions{'2d' if is_2d else '1d'}",
            prepare_case[1],
            {
                **prepare_case[2],
                "IS_2D_POSITIONS": is_2d,
                "IS_K_MROPE": True,
                "CACHE_HAS_ROPE_POS": True,
                "MROPE_H": 11,
                "MROPE_W": 10,
            },
            prepare_case[3],
            1,
        )
    yield (
        "hc-grouped-rmsnorm",
        hc["_grouped_gemma_rmsnorm_kernel"],
        dict(DIM=10240, NUM_GROUPS=4, W_SHARED=False, EPS=1e-6, launch_pdl=False),
        {},
        4,
    )
    yield (
        "hc-silu",
        hc["_hc_silu_kernel"],
        dict(DIM=320, HC=4, launch_pdl=False),
        {},
        4,
    )
    yield (
        "hc-gate-mix",
        hc["_hc_gate_mix_kernel"],
        dict(DIM=10240, HC=4, BLOCK_SIZE=512, launch_pdl=False),
        {},
        4,
    )
    for injection in (True, False):
        no_injection = {} if injection else {"inj_ptr": None}
        yield (
            f"hc-combine-injection-{injection}",
            hc["_hc_combine_kernel"],
            dict(
                HC_DIM=2560,
                HC=4,
                BLOCK_SIZE=512,
                launch_pdl=False,
                **no_injection,
            ),
            {},
            4,
        )
        yield (
            f"hc-combine-norm-injection-{injection}",
            hc["_hc_combine_norm_kernel"],
            dict(
                HC_DIM=2560,
                HC=4,
                W_SHARED=False,
                EPS=1e-6,
                BLOCK_SIZE=512,
                launch_pdl=False,
                **no_injection,
            ),
            {},
            4,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    failed = False
    for case in cases():
        try:
            result = compile_case(*case)
        except Exception as exc:
            failed = True
            result = {"case": case[0], "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
        print(json.dumps(result), flush=True)
    initialized = torch.cuda.is_initialized()
    report = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_initialized": initialized,
        "compile_only": True,
        "cases": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if failed or initialized:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
