# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Volta expert GEMMs preserve routed FP16 boundaries and FP32 accumulation."""

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import vllm.envs as envs
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    get_default_config,
    invoke_fused_moe_triton_kernel,
)
from vllm.triton_utils import tl

pytestmark = pytest.mark.skipif(
    not envs.VLLM_FLASH_NEXT_SM70,
    reason="Requires the dedicated Flash Next SM70 build",
)


class NativeExpertCalls(TorchDispatchMode):
    """Observe the real dispatcher without replacing native execution."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops._moe_C.flash_next_sm70_moe.default:
            self.calls.append((args[3] is None, args[7]))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("tokens", [1, 4, 16, 53, 201, 513])
@pytest.mark.parametrize("phase", ["gate_up", "down"])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_flash_next_expert_gemm_matches_fp32(tokens, phase, tp_size):
    """Cover naive routing, unrounded buffers, and 16/64-row expert groups."""
    torch.manual_seed(70)
    topk = 10 if phase == "gate_up" else 1
    intermediate = 640 // tp_size
    n, k = (2 * intermediate, 2560) if phase == "gate_up" else (2560, intermediate)
    inputs = torch.randn(tokens * 10 // topk, k, dtype=torch.float16, device="cuda")
    weight = torch.empty(512, n, k, dtype=torch.float16, device="cuda")
    weight.normal_().mul_(1 / math.sqrt(k))
    # Concentrate routes to exercise expert groups with multiple valid rows.
    host_weights, host_ids = torch.rand(tokens, 32).topk(10)
    host_weights /= host_weights.sum(-1, keepdim=True)
    routing = host_weights.cuda()
    ids = host_ids.to(device="cuda", dtype=torch.int32)
    config = get_default_config(tokens, 512, intermediate, 2560, 10, None)
    sorted_ids, experts, padded = _prepare_expert_assignment(
        ids, config, tokens, 10, 512, None
    )
    actual = torch.empty(tokens, 10, n, dtype=torch.float16, device="cuda")
    with NativeExpertCalls() as native:
        invoke_fused_moe_triton_kernel(
            inputs,
            weight,
            actual,
            None,
            None,
            None if phase == "gate_up" else routing,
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
    assert native.calls == [(phase == "gate_up", phase == "down")]
    expected = torch.empty_like(actual).view(-1, n)
    for expert in range(32):
        rows = (host_ids.view(-1) == expert).nonzero().view(-1).cuda()
        if rows.numel() == 0:
            continue
        result = inputs[rows // topk].float() @ weight[expert].float().T
        if topk == 1:
            result *= routing.view(-1)[rows, None]
        expected[rows] = result.half()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected.view_as(actual), rtol=1e-3, atol=2e-4)


@pytest.mark.parametrize("tokens", [1, 7, 9, 16])
@torch.inference_mode()
def test_flash_next_modular_experts_use_both_native_stages(tokens):
    """The real TP8 caller must dispatch its unweighted gate/up natively."""
    torch.manual_seed(70)
    intermediate, hidden, num_experts, topk = 80, 2560, 512, 10
    config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        in_dtype=torch.float16,
    )
    experts = TritonExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
    inputs = torch.randn(tokens, hidden, dtype=torch.float16, device="cuda") / 4
    w1 = torch.empty(
        num_experts, 2 * intermediate, hidden, dtype=torch.float16, device="cuda"
    )
    w2 = torch.empty(
        num_experts, hidden, intermediate, dtype=torch.float16, device="cuda"
    )
    w1.normal_().mul_(1 / math.sqrt(hidden))
    w2.normal_().mul_(1 / math.sqrt(intermediate))
    host_weights, host_ids = torch.rand(tokens, 32).topk(topk)
    host_weights /= host_weights.sum(-1, keepdim=True)
    routing = host_weights.cuda()
    ids = host_ids.to(device="cuda", dtype=torch.int32)
    workspace13_shape, workspace2_shape, output_shape = experts.workspace_shapes(
        M=tokens,
        N=2 * intermediate,
        K=hidden,
        topk=topk,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )
    workspace13 = inputs.new_empty(workspace13_shape)
    workspace2 = inputs.new_empty(workspace2_shape)
    actual = inputs.new_empty(output_shape)
    with NativeExpertCalls() as native:
        experts.apply(
            output=actual,
            hidden_states=inputs,
            w1=w1,
            w2=w2,
            topk_weights=routing,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    assert native.calls == [(True, False), (False, True)]

    routed = inputs.new_empty(tokens * topk, hidden)
    for expert in range(32):
        rows = (host_ids.view(-1) == expert).nonzero().view(-1).cuda()
        if rows.numel() == 0:
            continue
        gate_up = (inputs[rows // topk].float() @ w1[expert].float().T).half()
        gate, up = gate_up.chunk(2, dim=-1)
        silu = (gate.float() / (1 + torch.exp(-gate.float()))).half()
        activated = (silu.float() * up.float()).half()
        down = activated.float() @ w2[expert].float().T
        routed[rows] = (down * routing.view(-1)[rows, None]).half()
    expected = routed.view(tokens, topk, hidden).float().sum(dim=1).half()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-4)


def test_flash_next_native_weighted_gemm_requires_routing_weights():
    """Optional weights are legal only for an unweighted native operation."""
    inputs = torch.ones(1, 16, dtype=torch.float16, device="cuda")
    weight = torch.ones(1, 16, 16, dtype=torch.float16, device="cuda")
    output = torch.empty_like(inputs)
    experts = torch.zeros(1, dtype=torch.int32, device="cuda")
    padded = torch.ones(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="(?i)routing weights"):
        torch.ops._moe_C.flash_next_sm70_moe(
            inputs, weight, output, None, None, experts, padded, True, 1, 16
        )
