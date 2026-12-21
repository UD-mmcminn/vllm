// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "core/registration.h"
#include "moe_ops.h"

#include <torch/csrc/stable/library.h>

void flash_next_sm70_moe(
    const torch::stable::Tensor& a, const torch::stable::Tensor& b,
    torch::stable::Tensor& c,
    const std::optional<torch::stable::Tensor>& weights,
    const std::optional<torch::stable::Tensor>& sorted,
    const torch::stable::Tensor& experts, const torch::stable::Tensor& padded,
    bool weighted, int64_t topk, int64_t block_m, bool prefer_gemv);

STABLE_TORCH_LIBRARY_FRAGMENT(_moe_C, m) {
  m.def(
      "flash_next_sm70_moe(Tensor a, Tensor b, Tensor! c, Tensor? weights, "
      "Tensor? sorted, Tensor experts, Tensor padded, bool weighted, "
      "int topk, int block_m, bool prefer_gemv=False) -> ()");
  m.def(
      "topk_softmax(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "token_expert_indices, Tensor gating_output, bool renormalize, Tensor? "
      "bias, Tensor? is_padding) -> ()");
  m.def(
      "topk_sigmoid(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "token_expert_indices, Tensor gating_output, bool renormalize, "
      "Tensor? bias, float routed_scaling_factor, Tensor? is_padding) -> ()");
  m.def(
      "moe_sum(Tensor input, Tensor! output, Tensor? topk_ids=None, "
      "Tensor? expert_map=None) -> ()");
  m.def(
      "moe_align_block_size(Tensor topk_ids, int num_experts,"
      "                     int block_size, Tensor! sorted_token_ids,"
      "                     Tensor! experts_ids,"
      "                     Tensor! num_tokens_post_pad,"
      "                     Tensor? maybe_expert_map,"
      "                     Tensor(a!)? scatter_idx=None) -> ()");
  m.def(
      "batched_moe_align_block_size(int max_tokens_per_batch,"
      "                     int block_size, Tensor expert_num_tokens,"
      "                     Tensor! sorted_token_ids,"
      "                     Tensor! experts_ids,"
      "                     Tensor! num_tokens_post_pad) -> ()");
  m.def(
      "moe_lora_align_block_size(Tensor topk_ids,"
      "                     Tensor token_lora_mapping,"
      "                     int num_experts,"
      "                     int block_size, int max_loras, "
      "                     int max_num_tokens_padded, "
      "                     int max_num_m_blocks, "
      "                     Tensor !sorted_token_ids,"
      "                     Tensor !experts_ids,"
      "                     Tensor !num_tokens_post_pad,"
      "                     Tensor !adapter_enabled,"
      "                     Tensor !lora_ids,"
      "                     Tensor? maybe_expert_map) -> () ");
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CUDA, m) {
  m.impl("flash_next_sm70_moe", TORCH_BOX(&flash_next_sm70_moe));
  m.impl("topk_softmax", TORCH_BOX(&topk_softmax));
  m.impl("topk_sigmoid", TORCH_BOX(&topk_sigmoid));
  m.impl("moe_sum", TORCH_BOX(&moe_sum));
  m.impl("moe_align_block_size", TORCH_BOX(&moe_align_block_size));
  m.impl("batched_moe_align_block_size",
         TORCH_BOX(&batched_moe_align_block_size));
  m.impl("moe_lora_align_block_size", TORCH_BOX(&moe_lora_align_block_size));
}

REGISTER_EXTENSION(_moe_C_stable_libtorch)
