# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small synthetic GPU component checks for the Flash Next SM70 port.

Run after building the dedicated port, for example:
  VLLM_FLASH_NEXT_SM70=1 .venv/bin/python tools/smoke_flash_next_sm70.py

This executes CUDA kernels on one GPU. It loads no checkpoint and does not test
the complete model, multi-GPU communication, scheduler, or generation. Optional
``--checks conv gdn`` exercises short prefill/decode state transitions; first
use includes Triton JIT compilation and autotuning.
"""

import argparse
import json
import math
import os


def core_checks(torch, device):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    generator = torch.Generator().manual_seed(70)
    inputs = torch.randn(7, 2560, generator=generator).to(device).half()
    weight = torch.randn(2560, generator=generator).to(device).half()
    output = torch.empty_like(inputs)
    ops.rms_norm(output, inputs, weight, 1e-6)
    reference = (
        inputs.float()
        * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + 1e-6)
        * weight.float()
    ).half()
    torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)
    rms_error = (output.float() - reference.float()).abs().max().item()

    gate_up = torch.randn(7, 640, generator=generator).to(device).half()
    gate, up = gate_up.chunk(2, -1)
    activated = torch.empty_like(gate)
    torch.ops._C.silu_and_mul(activated, gate_up)
    # Native SiLU returns scalar_t before the multiplication by up.
    reference = (torch.nn.functional.silu(gate.float()).half() * up).half()
    torch.testing.assert_close(activated, reference, rtol=1e-3, atol=1e-3)
    silu_error = (activated.float() - reference.float()).abs().max().item()

    # Flash Next routes to ten of 512 experts. These logits have no ties.
    logits = torch.randn(7, 512, generator=generator).to(device)
    weights, ids, _ = fused_topk(inputs, logits, 10, renormalize=True)
    expected_weights, expected_ids = logits.softmax(-1).topk(10, dim=-1)
    expected_weights /= expected_weights.sum(-1, keepdim=True)
    torch.testing.assert_close(ids.long(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-6, atol=1e-7)
    assert torch.isfinite(output).all() and torch.isfinite(activated).all()
    return {
        "rms_norm_max_abs_error": rms_error,
        "silu_max_abs_error": silu_error,
        "router_expert_ids_match": True,
    }


def moe_checks(torch, device):
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    generator = torch.Generator().manual_seed(71)
    experts, hidden, intermediate, topk = 8, 64, 32, 2
    w1 = (
        (
            torch.randn(experts, 2 * intermediate, hidden, generator=generator)
            / math.sqrt(hidden)
        )
        .to(device)
        .half()
    )
    w2 = (
        (
            torch.randn(experts, hidden, intermediate, generator=generator)
            / math.sqrt(intermediate)
        )
        .to(device)
        .half()
    )
    results = []
    for batch_size in (1, 4, 16):
        inputs = torch.randn(batch_size, hidden, generator=generator).to(device).half()
        logits = torch.randn(batch_size, experts, generator=generator)
        weights, ids = logits.softmax(-1).topk(topk, dim=-1)
        weights /= weights.sum(-1, keepdim=True)
        actual = fused_experts(
            inputs,
            w1,
            w2,
            weights.to(device),
            ids.to(device, dtype=torch.int32),
        )
        # Independent PyTorch expert loop with the same FP16 tensor boundaries.
        reference = torch.zeros_like(inputs, dtype=torch.float32)
        for row in range(batch_size):
            for choice in range(topk):
                expert = ids[row, choice].item()
                gate_up = torch.nn.functional.linear(
                    inputs[row].float(), w1[expert].float()
                ).half()
                gate, up = gate_up.chunk(2)
                activation = (torch.nn.functional.silu(gate.float()).half() * up).half()
                down = torch.nn.functional.linear(
                    activation.float(), w2[expert].float()
                )
                weighted = (down * weights[row, choice].item()).half()
                reference[row] += weighted.float()
        reference = reference.half()
        assert torch.isfinite(actual).all(), "MoE produced non-finite output"
        torch.testing.assert_close(actual, reference, rtol=3e-3, atol=1e-3)
        max_error = (actual.float() - reference.float()).abs().max().item()
        results.append(
            {
                "batch_size": batch_size,
                "max_abs_error": max_error,
            }
        )
    return results


def ple_checks(torch, device):
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        _lookup_ple_embedding_from_pinned_kernel,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # A tiny vocabulary shard: own rows [4, 8), and zero all other IDs.
    # Real CPU PLE uses the same byte-copy kernel on ETP-sharded host tables.
    table = torch.empty(4, 160, dtype=torch.float16, pin_memory=True)
    table.copy_(torch.arange(table.numel()).reshape_as(table).float() / 32)
    accelerator_view = get_accelerator_view_from_cpu_tensor(table)
    ids = torch.tensor([[4, 7], [2, 8]], dtype=torch.int64, device=device)
    output = torch.empty(*ids.shape, table.shape[1], dtype=table.dtype, device=device)
    # The kernel annotates both storage pointers as uint8, as in production.
    _lookup_ple_embedding_from_pinned_kernel[(ids.numel(),)](
        accelerator_view,
        ids,
        output,
        table.shape[1] * table.element_size(),
        4,
        8,
        BLOCK_D=512,
    )
    expected = torch.zeros_like(output, device="cpu")
    expected[0, 0] = table[0]
    expected[0, 1] = table[3]
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    assert table.device.type == "cpu" and table.is_pinned()
    return {"host_weight_remains_pinned": True, "owned_and_unowned_rows_match": True}


def _delta_reference(torch, q, k, v, g, beta, state, normalize_qk=False):
    """Sequential FP32 delta rule, independent of the chunked implementation."""
    q, k, state = q.float(), k.float(), state.float().clone()
    if normalize_qk:
        q *= torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k *= torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    repeat = v.shape[-2] // k.shape[-2]
    q = q.repeat_interleave(repeat, dim=-2) * k.shape[-1] ** -0.5
    k = k.repeat_interleave(repeat, dim=-2)
    outputs = []
    for token in range(q.shape[0]):
        state *= g[token].exp()[:, None, None]
        delta = v[token].float() - (state * k[token, :, None, :]).sum(-1)
        delta *= beta[token, :, None]
        state += delta[:, :, None] * k[token, :, None, :]
        outputs.append((state * q[token, :, None, :]).sum(-1))
    return torch.stack(outputs).to(v.dtype), state


def gdn_checks(torch, device):
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    generator = torch.Generator().manual_seed(72)
    key_heads, value_heads, dim = 4, 12, 128  # Flash Next TP4 head dimensions.
    a_log = torch.randn(value_heads, generator=generator) * 0.1
    dt_bias = (torch.randn(value_heads, generator=generator) * 0.1).half()
    results = []
    for lengths in ([65], [1, 7, 63, 65]):
        batch, total = len(lengths), sum(lengths)
        q = torch.randn(total, key_heads, dim, generator=generator)
        k = torch.randn(total, key_heads, dim, generator=generator)
        # Prefill materializes normalized queries and keys in FP16.
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).half()
        k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).half()
        v = (torch.randn(total, value_heads, dim, generator=generator) * 0.2).half()
        a = (torch.randn(total, value_heads, generator=generator) * 0.2).half()
        b = (torch.randn(total, value_heads, generator=generator) * 0.2).half()
        g = -a_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
        beta = b.float().sigmoid()
        initial = torch.randn(batch, value_heads, dim, dim, generator=generator) * 0.02
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        initial_gpu = initial.to(device)
        output, final_state = chunk_gated_delta_rule(
            q=q.unsqueeze(0).to(device),
            k=k.unsqueeze(0).to(device),
            v=v.unsqueeze(0).to(device),
            g=g.unsqueeze(0).to(device),
            beta=beta.unsqueeze(0).to(device),
            initial_state=initial_gpu,
            output_final_state=True,
            cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        )
        reference_outputs, reference_states = [], []
        for row, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            reference, state = _delta_reference(
                torch,
                q[start:end],
                k[start:end],
                v[start:end],
                g[start:end],
                beta[start:end],
                initial[row],
            )
            reference_outputs.append(reference)
            reference_states.append(state)
        expected = torch.cat(reference_outputs)
        expected_state = torch.stack(reference_states)
        actual = output.squeeze(0).cpu()
        actual_state = final_state.cpu()
        assert output.dtype == torch.float16 and final_state.dtype == torch.float32
        assert torch.isfinite(actual).all() and torch.isfinite(actual_state).all()
        torch.testing.assert_close(actual, expected, rtol=3e-3, atol=1e-3)
        torch.testing.assert_close(actual_state, expected_state, rtol=3e-3, atol=1e-3)
        torch.testing.assert_close(initial_gpu.cpu(), initial, rtol=0, atol=0)
        prefill_error = (actual - expected).abs().max().item()
        prefill_state_error = (actual_state - expected_state).abs().max().item()

        # Carry prefill state into independent, nonconsecutive request slots.
        slots = torch.arange(1, 2 * batch, 2).flip(0)
        reference_cache = (
            torch.randn(2 * batch + 1, value_heads, dim, dim, generator=generator)
            * 0.02
        )
        reference_cache[slots] = actual_state
        untouched = torch.ones(reference_cache.shape[0], dtype=torch.bool)
        untouched[slots] = False
        untouched_states = reference_cache[untouched].clone()
        cache = reference_cache.to(device)
        decode_error, decode_state_error = 0.0, 0.0
        for step in range(2 + int(batch == 4)):
            active_slots = slots.clone() if step == 0 else slots.flip(0).clone()
            if step == 2:
                active_slots[1:3] = torch.tensor([0, -1])
            mixed = torch.randn(
                batch, 2 * key_heads * dim + value_heads * dim, generator=generator
            ).half()
            a = (torch.randn(batch, value_heads, generator=generator) * 0.2).half()
            b = (torch.randn(batch, value_heads, generator=generator) * 0.2).half()
            q, k, v = mixed.split(
                [key_heads * dim, key_heads * dim, value_heads * dim], dim=-1
            )
            q, k = q.reshape(batch, key_heads, dim), k.reshape(batch, key_heads, dim)
            v = v.reshape(batch, value_heads, dim)
            g = -a_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
            beta = b.float().sigmoid()
            expected = torch.zeros(batch, 1, value_heads, dim, dtype=torch.float16)
            for row, slot in enumerate(active_slots.tolist()):
                if slot > 0:
                    expected[row], reference_cache[slot] = _delta_reference(
                        torch,
                        q[row : row + 1],
                        k[row : row + 1],
                        v[row : row + 1],
                        g[row : row + 1],
                        beta[row : row + 1],
                        reference_cache[slot],
                        normalize_qk=True,
                    )
            output = torch.full_like(expected, float("nan"), device=device)
            _, returned_cache = fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed.to(device),
                a=a.to(device),
                b=b.to(device),
                A_log=a_log.to(device),
                dt_bias=dt_bias.to(device),
                scale=dim**-0.5,
                initial_state=cache,
                out=output,
                ssm_state_indices=active_slots.to(device, dtype=torch.int32),
                use_qk_l2norm_in_kernel=True,
            )
            assert returned_cache.data_ptr() == cache.data_ptr()
            actual, actual_cache = output.cpu(), cache.cpu()
            assert torch.isfinite(actual).all() and torch.isfinite(actual_cache).all()
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-5)
            torch.testing.assert_close(
                actual_cache, reference_cache, rtol=2e-4, atol=1e-5
            )
            if step == 2:
                inactive = active_slots <= 0
                torch.testing.assert_close(
                    actual[inactive], expected[inactive], rtol=0, atol=0
                )
            torch.testing.assert_close(
                actual_cache[untouched], untouched_states, rtol=0, atol=0
            )
            decode_error = max(decode_error, (actual - expected).abs().max().item())
            decode_state_error = max(
                decode_state_error, (actual_cache - reference_cache).abs().max().item()
            )
        results.append(
            {
                "batch_size": batch,
                "prefill_lengths": lengths,
                "prefill_max_abs_error": prefill_error,
                "prefill_state_max_abs_error": prefill_state_error,
                "decode_max_abs_error": decode_error,
                "decode_state_max_abs_error": decode_state_error,
                "request_reordering_checked": batch > 1,
                "null_and_padding_rows_checked": batch == 4,
                "untouched_slots_match_exactly": True,
            }
        )
    return results


def _conv_reference(torch, inputs, history, weight, bias):
    """FP32 depthwise convolution followed by SiLU, with exact token history."""
    window = torch.cat([history, inputs.T], dim=-1)
    terms = window.float().unfold(-1, weight.shape[-1], 1) * weight[:, None, :].float()
    output = torch.nn.functional.silu(terms.sum(-1) + bias[:, None].float()).half()
    return output.T, window[:, -(weight.shape[-1] - 1) :].clone()


def conv_checks(torch, device):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )

    generator = torch.Generator().manual_seed(73)
    channels, width = 2560, 4  # Flash Next TP4: Q512 + K512 + V1536.
    weight = (torch.randn(channels, width, generator=generator) * 0.2).half()
    bias = (torch.randn(channels, generator=generator) * 0.02).half()
    results = []
    for lengths in ([9], [9, 1, 7, 3]):
        batch = len(lengths)
        slots = torch.arange(1, 2 * batch, 2).flip(0)
        reference_cache = (
            torch.randn(2 * batch + 1, channels, width - 1, generator=generator) * 0.2
        ).half()
        cache = reference_cache.to(device)
        has_initial = torch.tensor([row % 2 == 0 for row in range(batch)])
        requests = [
            (torch.randn(length, channels, generator=generator) * 0.2).half()
            for length in lengths
        ]
        reference_outputs = []
        offsets = [0]
        for row, inputs in enumerate(requests):
            history = reference_cache[slots[row]].clone()
            if not has_initial[row]:
                history.zero_()
            output, state = _conv_reference(torch, inputs, history, weight, bias)
            reference_outputs.append(output)
            reference_cache[slots[row]] = state
            offsets.append(offsets[-1] + inputs.shape[0])
        output = causal_conv1d_fn(
            torch.cat(requests).to(device).T,
            weight.to(device),
            bias.to(device),
            cache,
            torch.tensor(offsets, dtype=torch.int32, device=device),
            cache_indices=slots.to(device, dtype=torch.int32),
            has_initial_state=has_initial.to(device),
            activation="silu",
            validate_data=True,
        )
        expected = torch.cat(reference_outputs)
        actual = output.T.cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-4)
        torch.testing.assert_close(cache.cpu(), reference_cache, rtol=0, atol=0)
        prefill_error = (actual - expected).abs().max().item()
        decode_error = 0.0
        for step in range(2):
            active_slots = slots if step == 0 else slots.flip(0)
            inputs = (torch.randn(batch, channels, generator=generator) * 0.2).half()
            expected = torch.empty_like(inputs)
            for row, slot in enumerate(active_slots.tolist()):
                reference, reference_cache[slot] = _conv_reference(
                    torch,
                    inputs[row : row + 1],
                    reference_cache[slot],
                    weight,
                    bias,
                )
                expected[row] = reference[0]
            output = causal_conv1d_update(
                inputs.to(device),
                cache,
                weight.to(device),
                bias.to(device),
                activation="silu",
                conv_state_indices=active_slots.to(device, dtype=torch.int32),
                validate_data=True,
                out=torch.empty_like(inputs, device=device),
            )
            actual = output.cpu()
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-4)
            torch.testing.assert_close(cache.cpu(), reference_cache, rtol=0, atol=0)
            decode_error = max(decode_error, (actual - expected).abs().max().item())
        results.append(
            {
                "batch_size": batch,
                "prefill_lengths": lengths,
                "prefill_max_abs_error": prefill_error,
                "decode_max_abs_error": decode_error,
                "request_reordering_checked": batch > 1,
                "all_history_slots_match_exactly": True,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=("core", "moe", "ple", "gdn", "conv"),
        default=["core", "moe", "ple"],
    )
    args = parser.parse_args()
    if os.environ.get("VLLM_FLASH_NEXT_SM70") != "1":
        parser.error("Set VLLM_FLASH_NEXT_SM70=1 for this dedicated port check")

    import torch

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    capability = torch.cuda.get_device_capability(device)
    if capability != (7, 0):
        parser.error(f"This check targets SM70; selected device is SM{capability}")
    torch.backends.cuda.matmul.allow_tf32 = False
    if set(args.checks) & {"gdn", "conv"}:
        torch.set_num_threads(1)
    report = {
        "component_check_only": True,
        "checkpoint_loaded": False,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checks": {},
    }
    checks = {
        "core": core_checks,
        "moe": moe_checks,
        "ple": ple_checks,
        "gdn": gdn_checks,
        "conv": conv_checks,
    }
    with torch.inference_mode():
        for name in args.checks:
            report["checks"][name] = checks[name](torch, device)
            torch.cuda.synchronize(device)
            print(f"PASS: {name}", flush=True)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
