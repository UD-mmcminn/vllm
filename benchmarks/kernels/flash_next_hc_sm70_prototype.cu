// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Isolated benchmark library; no vLLM runtime registration.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

__device__ float dot(const half* x, const half* w, int k) {
  const int lane = threadIdx.x % 32;
  float lo = 0, hi = 0;
  for (int i = lane; i < k / 2; i += 32) {
    const float2 a = __half22float2(reinterpret_cast<const half2*>(x)[i]);
    const float2 b = __half22float2(reinterpret_cast<const half2*>(w)[i]);
    lo = fmaf(a.x, b.x, lo);
    hi = fmaf(a.y, b.y, hi);
  }
  float sum = lo + hi;
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  return sum;
}

__global__ void down_silu(const half* x, const half* w, half* y,
                          half* injection, int batch) {
  const int col = blockIdx.x * 4 + threadIdx.x / 32;
  const int row = blockIdx.y;
  if (col >= 324 || row >= batch) return;
  float value = dot(x + row * 10240, w + col * 10240, 10240);
  if (threadIdx.x % 32 == 0) {
    const half rounded = __float2half_rn(value);
    if (col < 320) {
      value = __half2float(rounded) * 0.25f;
      y[row * 320 + col] = __float2half_rn(value / (1.f + expf(-value)));
    } else {
      injection[row * 4 + col - 320] = rounded;
    }
  }
}

__global__ void up_gate(const half* low, const half* x, const half* w,
                        half* y, int batch) {
  const int col = blockIdx.x * 4 + threadIdx.x / 32;
  const int row = blockIdx.y;
  if (col >= 2560 || row >= batch) return;
  float result = 0;
  for (int stream = 0; stream < 4; ++stream) {
    const int offset = stream * 2560 + col;
    float gate = dot(low + row * 320, w + offset * 320, 320);
    if (threadIdx.x % 32 == 0) {
      gate = __half2float(__float2half_rn(gate));
      result += __half2float(x[row * 10240 + offset]) /
                (1.f + expf(-gate));
    }
  }
  if (threadIdx.x % 32 == 0)
    y[row * 2560 + col] = __float2half_rn(result * .25f);
}

extern "C" int hc_down(void* x, void* w, void* y, void* inj, int b,
                        void* stream) {
  down_silu<<<dim3(81, b), 128, 0, (cudaStream_t)stream>>>(
      (half*)x, (half*)w, (half*)y, (half*)inj, b);
  return cudaGetLastError();
}

extern "C" int hc_up(void* low, void* x, void* w, void* y, int b,
                      void* stream) {
  up_gate<<<dim3(640, b), 128, 0, (cudaStream_t)stream>>>(
      (half*)low, (half*)x, (half*)w, (half*)y, b);
  return cudaGetLastError();
}

__global__ void up_gate_wmma(const half* low, const half* x, const half* w,
                             half* y, int batch) {
  __shared__ __align__(32) half inputs[16 * 320];
  __shared__ __align__(32) float gates[4 * 16 * 16];
  for (int i = threadIdx.x; i < 16 * 320; i += 128)
    inputs[i] = i / 320 < batch ? low[i] : __float2half_rn(0);
  __syncthreads();
  const int stream = threadIdx.x / 32;
  const int col = blockIdx.x * 16;
  namespace wmma = nvcuda::wmma;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k = 0; k < 320; k += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::load_matrix_sync(a, inputs + k, 320);
    wmma::load_matrix_sync(b, w + (stream * 2560 + col) * 320 + k, 320);
    wmma::mma_sync(acc, a, b, acc);
  }
  wmma::store_matrix_sync(gates + stream * 256, acc, 16, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < batch * 16; i += 128) {
    const int row = i / 16;
    const int h = col + i % 16;
    float sum = 0;
    for (int s = 0; s < 4; ++s) {
      const float g = __half2float(__float2half_rn(gates[s * 256 + i]));
      sum += __half2float(x[row * 10240 + s * 2560 + h]) / (1.f + expf(-g));
    }
    y[row * 2560 + h] = __float2half_rn(sum * .25f);
  }
}

extern "C" int hc_up_wmma(void* low, void* x, void* w, void* y, int b,
                           void* stream) {
  up_gate_wmma<<<160, 128, 0, (cudaStream_t)stream>>>(
      (half*)low, (half*)x, (half*)w, (half*)y, b);
  return cudaGetLastError();
}
