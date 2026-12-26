#pragma once
#include "03_online.cuh"

// Rows up to this size are kept in shared memory (sm_86 allows 99 KB per block).
constexpr int SOFTMAX_CACHED_MAX_BYTES = 96 * 1024;

// Online softmax, but pass 1 also copies the row into shared memory, so the row
// is read from DRAM exactly once and pass 2 reads it from on-chip memory.
__global__ void softmax_cached_kernel(int rows, int cols, const float *in, float *out) {
  extern __shared__ __align__(16) float row[];
  const float *x = in + (size_t)blockIdx.x * cols;
  float *y = out + (size_t)blockIdx.x * cols;
  const bool vec = cols % 4 == 0;

  MaxSum acc = {-INFINITY, 0.0f};
  if (vec) {
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *r4 = reinterpret_cast<float4 *>(row);
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) {
      const float4 v = x4[i];
      r4[i] = v;
      acc = ms_add(ms_add(ms_add(ms_add(acc, v.x), v.y), v.z), v.w);
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      row[i] = x[i];
      acc = ms_add(acc, row[i]);
    }
  }
  const MaxSum stats = block_maxsum(acc);  // its __syncthreads also publishes row[]

  const float m = stats.m, inv = 1.0f / stats.s;
  if (vec) {
    const float4 *r4 = reinterpret_cast<const float4 *>(row);
    float4 *y4 = reinterpret_cast<float4 *>(y);
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) {
      const float4 v = r4[i];
      y4[i] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv,
                          expf(v.w - m) * inv);
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) y[i] = expf(row[i] - m) * inv;
  }
}

inline void softmax_cached(int rows, int cols, const float *in, float *out) {
  const size_t smem = (size_t)cols * sizeof(float);
  if (smem > SOFTMAX_CACHED_MAX_BYTES) return softmax_online(rows, cols, in, out);
  static bool attr_set = false;
  if (!attr_set) {
    CUDA_CHECK(cudaFuncSetAttribute(softmax_cached_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SOFTMAX_CACHED_MAX_BYTES));
    attr_set = true;
  }
  // Long rows get one block per SM, so give that block more warps to hide latency.
  const int threads = cols >= 8192 ? 1024 : 256;
  softmax_cached_kernel<<<rows, threads, smem>>>(rows, cols, in, out);
}
