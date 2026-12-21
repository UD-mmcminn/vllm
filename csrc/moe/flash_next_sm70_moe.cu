// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <mma.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "torch_utils.h"

namespace {

template <bool Naive, bool Weighted>
__global__ void flash_next_moe_gemv(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, const float* __restrict__ weights,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ experts,
    const int32_t* __restrict__ padded, int n, int k, int routes, int topk,
    int block_m) {
  const int group_start = blockIdx.x * block_m;
  if constexpr (!Naive) {
    if (group_start >= *padded) return;
  }
  const int expert = experts[blockIdx.x];
  const int col = blockIdx.y * 4 + threadIdx.x / 32;
  if (col >= n) return;
  const int lane = threadIdx.x % 32;
  for (int m = 0; m < (Naive ? 1 : block_m); ++m) {
    const int row = Naive ? static_cast<int>(blockIdx.x) : sorted[group_start + m];
    if (row < 0 || row >= routes) continue;
    float sum0 = 0.0f, sum1 = 0.0f;
    if (expert >= 0) {
      const auto* ax = reinterpret_cast<const half2*>(a + int64_t(row / topk) * k);
      const auto* bx = reinterpret_cast<const half2*>(b + (int64_t(expert) * n + col) * k);
      for (int i = lane; i < k / 2; i += 32) {
        const float2 av = __half22float2(__ldg(ax + i));
        const float2 bv = __half22float2(__ldg(bx + i));
        sum0 = fmaf(av.x, bv.x, sum0);
        sum1 = fmaf(av.y, bv.y, sum1);
      }
    }
    float value = sum0 + sum1;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (lane == 0) {
      if constexpr (Weighted) value *= weights[row];
      c[int64_t(row) * n + col] = __float2half_rn(value);
    }
  }
}

// Weights are [expert, output, input], hence column-major for WMMA's B.
template <bool Naive, bool Weighted>
__global__ void flash_next_moe_wmma(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, const float* __restrict__ weights,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ experts,
    const int32_t* __restrict__ padded, int n, int k, int routes, int topk,
    int block_m) {
  constexpr int tile_m = 16;
  constexpr int tile_n = 32;
  constexpr int tile_k = 64;
  const int m_start = blockIdx.x * tile_m;
  if constexpr (!Naive) {
    if (m_start >= *padded) return;
  }
  const int expert = experts[Naive ? blockIdx.x : m_start / block_m];
  const int n_start = blockIdx.y * tile_n;
  const int warp_n = n_start + (threadIdx.x / 32) * 16;
  __shared__ __align__(32) half a_tile[tile_m * tile_k];
  __shared__ __align__(32) float c_tile[tile_m * tile_n];
  __shared__ int row_ids[tile_m];

  if (threadIdx.x < tile_m) {
    row_ids[threadIdx.x] = Naive
        ? (threadIdx.x == 0 ? static_cast<int>(blockIdx.x) : routes)
        : sorted[m_start + threadIdx.x];
  }
  __syncthreads();

  if (expert < 0) {
    for (int i = threadIdx.x; i < tile_m * tile_n; i += blockDim.x) {
      const int row = row_ids[i / tile_n];
      const int col = n_start + i % tile_n;
      if (row >= 0 && row < routes && col < n) {
        c[int64_t(row) * n + col] = __float2half(0.0f);
      }
    }
    return;
  }

  namespace wmma = nvcuda::wmma;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int base_k = 0; base_k < k; base_k += tile_k) {
    for (int i = threadIdx.x; i < tile_m * tile_k; i += blockDim.x) {
      const int row = row_ids[i / tile_k];
      const int col = base_k + i % tile_k;
      a_tile[i] = row >= 0 && row < routes && col < k
                      ? a[int64_t(row / topk) * k + col]
                      : __float2half(0.0f);
    }
    __syncthreads();
    if (warp_n < n) {
      #pragma unroll
      for (int inner = 0; inner < tile_k; inner += 16) {
        if (base_k + inner < k) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
          wmma::load_matrix_sync(af, a_tile + inner, tile_k);
          wmma::load_matrix_sync(
              bf, b + (int64_t(expert) * n + warp_n) * k + base_k + inner, k);
          wmma::mma_sync(acc, af, bf, acc);
        }
      }
    }
    __syncthreads();
  }
  if (warp_n < n) {
    wmma::store_matrix_sync(c_tile + warp_n - n_start, acc, tile_n,
                            wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < tile_m * tile_n; i += blockDim.x) {
    const int row = row_ids[i / tile_n];
    const int col = n_start + i % tile_n;
    if (row >= 0 && row < routes && col < n) {
      float value = c_tile[i];
      if constexpr (Weighted) value *= weights[row];
      c[int64_t(row) * n + col] = __float2half_rn(value);
    }
  }
}

}  // namespace

void flash_next_sm70_moe(
    const torch::stable::Tensor& a, const torch::stable::Tensor& b,
    torch::stable::Tensor& c,
    const std::optional<torch::stable::Tensor>& weights,
    const std::optional<torch::stable::Tensor>& sorted,
    const torch::stable::Tensor& experts, const torch::stable::Tensor& padded,
    bool weighted, int64_t topk, int64_t block_m, bool prefer_gemv) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(a.scalar_type() == ScalarType::Half &&
                  b.scalar_type() == ScalarType::Half &&
                  c.scalar_type() == ScalarType::Half,
                  "Flash Next WMMA requires FP16 inputs and output");
  STD_TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_contiguous() &&
                  c.is_contiguous(),
                  "Flash Next WMMA requires contiguous CUDA tensors");
  STD_TORCH_CHECK(!weighted || weights.has_value(),
                  "Weighted Flash Next MoE requires routing weights");
  const torch::stable::Tensor* tensors[] = {&b, &c, &experts, &padded};
  for (const auto* tensor : tensors) {
    STD_TORCH_CHECK(tensor->is_cuda() && tensor->is_contiguous() &&
                    tensor->get_device_index() == a.get_device_index(),
                    "Flash Next WMMA tensors must share a CUDA device");
  }
  if (weights.has_value()) {
    STD_TORCH_CHECK(weights->is_cuda() && weights->is_contiguous() &&
                    weights->get_device_index() == a.get_device_index() &&
                    weights->scalar_type() == ScalarType::Float,
                    "Flash Next MoE routing weights must be contiguous FP32 "
                    "on the input CUDA device");
  }
  STD_TORCH_CHECK(experts.scalar_type() == ScalarType::Int &&
                  padded.scalar_type() == ScalarType::Int,
                  "Flash Next WMMA requires int32 routing indices");
  STD_TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && a.size(1) == b.size(2) &&
                  b.size(1) % 16 == 0 && b.size(2) % 16 == 0 &&
                  b.size(1) > 0 && b.size(2) > 0 && padded.numel() == 1 &&
                  topk > 0 && block_m > 0 && block_m % 16 == 0,
                  "Unsupported Flash Next WMMA shape");
  const int n = b.size(1), k = b.size(2), routes = a.size(0) * topk;
  STD_TORCH_CHECK(c.numel() == int64_t(routes) * n &&
                  (!weights.has_value() || weights->numel() == routes),
                  "Flash Next WMMA output/routing shape mismatch");
  if (routes == 0) return;
  const int32_t* sorted_ptr = nullptr;
  int blocks = routes;
  if (sorted.has_value()) {
    STD_TORCH_CHECK(sorted->scalar_type() == ScalarType::Int &&
                    sorted->is_cuda() && sorted->is_contiguous() &&
                    sorted->get_device_index() == a.get_device_index(),
                    "Invalid sorted routing indices");
    sorted_ptr = reinterpret_cast<const int32_t*>(sorted->const_data_ptr());
    blocks = (sorted->numel() + 15) / 16;
  }
  const torch::stable::accelerator::DeviceGuard guard(a.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(a.get_device_index());
  const auto* ap = reinterpret_cast<const half*>(a.const_data_ptr());
  const auto* bp = reinterpret_cast<const half*>(b.const_data_ptr());
  auto* cp = reinterpret_cast<half*>(c.mutable_data_ptr());
  const auto* wp = weights.has_value()
      ? reinterpret_cast<const float*>(weights->const_data_ptr()) : nullptr;
  const auto* ep = reinterpret_cast<const int32_t*>(experts.const_data_ptr());
  const auto* pp = reinterpret_cast<const int32_t*>(padded.const_data_ptr());
  if (prefer_gemv) {
    const int groups = sorted.has_value()
        ? (sorted->numel() + block_m - 1) / block_m : routes;
    const dim3 grid(groups, (n + 3) / 4);
#define LAUNCH_GEMV(NAIVE, WEIGHTED) \
    flash_next_moe_gemv<NAIVE, WEIGHTED><<<grid, 128, 0, stream>>>( \
        ap, bp, cp, wp, sorted_ptr, ep, pp, n, k, routes, topk, block_m)
    if (sorted.has_value()) {
      if (weighted) { LAUNCH_GEMV(false, true); }
      else { LAUNCH_GEMV(false, false); }
    } else {
      if (weighted) { LAUNCH_GEMV(true, true); }
      else { LAUNCH_GEMV(true, false); }
    }
#undef LAUNCH_GEMV
    const cudaError_t error = cudaGetLastError();
    STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
    return;
  }
  const dim3 grid(blocks, (n + 31) / 32);
#define LAUNCH(NAIVE, WEIGHTED) \
  flash_next_moe_wmma<NAIVE, WEIGHTED><<<grid, 64, 0, stream>>>( \
      ap, bp, cp, wp, sorted_ptr, ep, pp, n, k, routes, topk, block_m)
  if (sorted.has_value()) {
    if (weighted) {
      LAUNCH(false, true);
    } else {
      LAUNCH(false, false);
    }
  } else {
    if (weighted) {
      LAUNCH(true, true);
    } else {
      LAUNCH(true, false);
    }
  }
#undef LAUNCH
  const cudaError_t error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
