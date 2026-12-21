# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A stacked parameter that received only some of its shards must be reported.

`track_weights_loading` diffs parameter names, so `qkv_proj.weight` counts as
loaded once any one shard is written. These tests pin the shard-level check
that closes that gap for `QKVParallelLinear` and `MergedColumnParallelLinear`.
"""

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.qwen4_exp.nvidia.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.models.qwen4_exp.nvidia.model import _EXTRA_WEIGHTS_MAPPER

HIDDEN = 8
HEAD = 2

pytestmark = [pytest.mark.cpu_test, pytest.mark.usefixtures("dist_init")]


def shard(shape: tuple[int, ...], shard_id) -> torch.Tensor:
    weight = torch.ones(shape)
    weight.shard_id = shard_id
    return weight


def load(layer: nn.Module, *weights: tuple[str, torch.Tensor]) -> set[str]:
    return set(layer.load_weights(weights))


def make_qkv(total_num_heads: int = 2) -> QKVParallelLinear:
    return QKVParallelLinear(HIDDEN, HEAD, total_num_heads, total_num_kv_heads=1)


Q = ("weight", shard((2 * HEAD, HIDDEN), "q"))
K = ("weight", shard((HEAD, HIDDEN), "k"))
V = ("weight", shard((HEAD, HIDDEN), "v"))


def test_qkv_reports_shards_the_checkpoint_never_filled():
    layer = make_qkv()
    load(layer, Q)
    assert layer.pop_missing_shards() == ["weight.k", "weight.v"]

    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []


def test_qkv_stacked_on_disk_fills_every_shard():
    layer = make_qkv()
    load(layer, ("weight", torch.ones(4 * HEAD, HIDDEN)))
    assert layer.pop_missing_shards() == []


def test_record_is_per_load_so_a_reload_cannot_coast_on_the_first():
    layer = make_qkv()
    load(layer, Q, K, V)
    assert layer.pop_missing_shards() == []

    load(layer, K, V)
    assert layer.pop_missing_shards() == ["weight.q"]


def test_each_parameter_is_checked_on_its_own():
    """A complete weight must not hide a bias that is missing a shard."""
    layer = make_qkv()
    load(layer, Q, K, V, ("bias", shard((2 * HEAD,), "q")))
    assert layer.pop_missing_shards() == ["bias.k", "bias.v"]


def test_shard_with_no_rows_is_never_expected():
    """Cross-attention kv_proj is a QKV layer with zero query heads."""
    layer = make_qkv(total_num_heads=0)
    load(layer, K, V)
    assert layer.pop_missing_shards() == []


def test_unknown_shard_id_is_rejected():
    with pytest.raises(ValueError, match="should be one of"):
        make_qkv().validate_shard_id("x")


def test_merged_column_tuple_shard_is_one_span():
    layer = MergedColumnParallelLinear(HIDDEN, [4, 4, 4], bias=False)
    load(layer, ("weight", shard((8, HIDDEN), (0, 1))))
    assert layer.pop_missing_shards() == ["weight.2"]

    load(
        layer, ("weight", shard((8, HIDDEN), (0, 1))), ("weight", shard((4, HIDDEN), 2))
    )
    assert layer.pop_missing_shards() == []


def test_minimax_m3_qkv_with_indexer_loads_all_shards():
    layer = MinimaxM3QKVParallelLinearWithIndexer(
        HIDDEN,
        HEAD,
        total_num_heads=2,
        total_num_kv_heads=1,
        total_num_index_heads=1,
        index_head_size=HEAD,
    )
    index_q = ("weight", shard((HEAD, HIDDEN), "index_q"))
    index_k = ("weight", shard((HEAD, HIDDEN), "index_k"))
    load(layer, Q, K, V, index_q, index_k)
    assert layer.pop_missing_shards() == []


def test_loader_lists_missing_shards_as_weights_not_loaded():
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.qkv_proj = make_qkv()
    loaded = {f"layer.qkv_proj.{name}" for name in load(model.layer.qkv_proj, Q)}

    loader = DefaultModelLoader(LoadConfig())
    with pytest.raises(ValueError, match="not initialized from checkpoint") as exc:
        loader.track_weights_loading(model, loaded)
    assert "'layer.qkv_proj.weight.k'" in str(exc.value)
    assert "'layer.qkv_proj.weight.v'" in str(exc.value)


def make_hc_model(
    dtype: torch.dtype, *, lowrank: int = 16, use_combine: bool = True
) -> nn.Module:
    model = nn.Module()
    name = "attn_hyper_connection" if use_combine else "hyper_connection_mixer"
    model.add_module(
        name,
        GatedResidual(
            HyperConnectionConfig(
                hidden_size=8, hc_count=4, hc_lowrank=lowrank, params_dtype=dtype
            ),
            use_combine=use_combine,
            prefix=name,
        ),
    )
    return model


def hc_checkpoint(model: nn.Module, value: float) -> list[tuple[str, torch.Tensor]]:
    name, hc = next(iter(model.named_children()))
    dtype = hc.hc_norm.weight.dtype
    weights = [
        (f"{name}.hc_norm.weight", torch.full_like(hc.hc_norm.weight, value)),
        (
            f"{name}.input_mix_weight_down.weight",
            torch.full((hc.hc_lowrank, hc.hyper_hidden_size), value + 1, dtype=dtype),
        ),
    ]
    if hc.use_combine:
        weights.append(
            (
                f"{name}.block_inject_weight.weight",
                torch.full((hc.hc_count, hc.hyper_hidden_size), value + 2, dtype=dtype),
            )
        )
    weights.append(
        (
            f"{name}.input_mix_weight_up.weight",
            torch.full_like(hc.input_mix_weight_up.weight, value + 3),
        )
    )
    return weights


def load_hc(model: nn.Module, weights: list[tuple[str, torch.Tensor]]) -> set[str]:
    return AutoWeightsLoader(model).load_weights(weights, mapper=_EXTRA_WEIGHTS_MAPPER)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_qwen4_hc_padding_initialized_on_each_load(dtype: torch.dtype):
    """Checkpoint shards fill learned rows; each load writes synthetic padding."""
    model = make_hc_model(dtype)
    hc = model.attn_hyper_connection
    packed = hc.input_mix_weight_down_block_inject.weight
    learned_rows = hc.hc_lowrank + hc.hc_count
    assert hc.pad_size == 12
    tracker = DefaultModelLoader(LoadConfig())
    for value in (1.0, 5.0):
        # A reload must initialize the tail, rather than only mark it present.
        with torch.no_grad():
            packed[learned_rows:].fill_(17)
        loaded = load_hc(model, hc_checkpoint(model, value))
        tracker.track_weights_loading(model, loaded)
        torch.testing.assert_close(
            packed[: hc.hc_lowrank],
            torch.full_like(packed[: hc.hc_lowrank], value + 1),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            packed[hc.hc_lowrank : learned_rows],
            torch.full_like(packed[hc.hc_lowrank : learned_rows], value + 2),
            rtol=0,
            atol=0,
        )
        assert torch.count_nonzero(packed[learned_rows:]).item() == 0
        torch.testing.assert_close(
            hc.hc_norm.weight, torch.full_like(hc.hc_norm.weight, value), rtol=0, atol=0
        )
        torch.testing.assert_close(
            hc.input_mix_weight_up.weight,
            torch.full_like(hc.input_mix_weight_up.weight, value + 3),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("reload", [False, True], ids=["first-load", "reload"])
@pytest.mark.parametrize(
    "missing_name,missing_shard",
    [("input_mix_weight_down.weight", 0), ("block_inject_weight.weight", 1)],
    ids=["missing-down", "missing-injection"],
)
def test_qwen4_hc_padding_does_not_hide_missing_learned_shards(
    dtype: torch.dtype, reload: bool, missing_name: str, missing_shard: int
):
    model = make_hc_model(dtype)
    tracker = DefaultModelLoader(LoadConfig())
    if reload:
        loaded = load_hc(model, hc_checkpoint(model, 1.0))
        tracker.track_weights_loading(model, loaded)
    weights = [
        (name, tensor)
        for name, tensor in hc_checkpoint(model, 5.0)
        if name != f"attn_hyper_connection.{missing_name}"
    ]
    loaded = load_hc(model, weights)
    with pytest.raises(ValueError, match="not initialized from checkpoint") as error:
        tracker.track_weights_loading(model, loaded)
    assert (
        "attn_hyper_connection.input_mix_weight_down_block_inject."
        f"weight.{missing_shard}"
    ) in str(error.value)


@pytest.mark.parametrize("lowrank,use_combine", [(12, True), (16, False)])
def test_qwen4_hc_without_padding_loads_only_checkpoint_weights(lowrank, use_combine):
    model = make_hc_model(torch.float16, lowrank=lowrank, use_combine=use_combine)
    _, hc = next(iter(model.named_children()))
    assert hc.pad_size == 0
    loaded = load_hc(model, hc_checkpoint(model, 2.0))
    DefaultModelLoader(LoadConfig()).track_weights_loading(model, loaded)
