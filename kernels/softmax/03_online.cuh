#pragma once
#include "../common.cuh"

#define SOFTMAX_ONLINE_BLOCK 256

// Running (max, sum of exp(x - max)) for a stream of values. Adding x either
// extends the sum or, if x is a new max, rescales the old sum to the new max.
struct MaxSum {
  float m, s;
};

__device__ __forceinline__ MaxSum ms_add(MaxSum a, float x) {
  if (x > a.m) return {x, a.s * expf(a.m - x) + 1.0f};
  return {a.m, a.s + expf(x - a.m)};
}

__device__ __forceinline__ MaxSum ms_combine(MaxSum a, MaxSum b) {
  if (a.m == -INFINITY) return b;  // an empty side contributes nothing (avoids inf - inf)
  if (b.m == -INFINITY) return a;
  const float m = fmaxf(a.m, b.m);
  return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

// Block-wide combine of every thread's partial: shuffles within each warp, then
// one thread merges the per-warp results. Every thread gets the row's (max, sum).
__device__ __forceinline__ MaxSum block_maxsum(MaxSum acc) {
  __shared__ MaxSum warp_part[32];
  __shared__ MaxSum row_stats;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int offset = 16; offset > 0; offset /= 2) {
    const MaxSum other = {__shfl_xor_sync(0xffffffff, acc.m, offset),
                          __shfl_xor_sync(0xffffffff, acc.s, offset)};
    acc = ms_combine(acc, other);
  }
  if (lane == 0) warp_part[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    MaxSum total = warp_part[0];
    for (int w = 1; w < blockDim.x / 32; w++) total = ms_combine(total, warp_part[w]);
    row_stats = total;
  }
  __syncthreads();
  return row_stats;
}

__global__ void softmax_online_kernel(int rows, int cols, const float *in, float *out) {
  const float *x = in + (size_t)blockIdx.x * cols;
  float *y = out + (size_t)blockIdx.x * cols;
  const bool vec = cols % 4 == 0;  // rows stay 16-byte aligned

  // Pass 1: max and sum together, in one read of the row.
  MaxSum acc = {-INFINITY, 0.0f};
  if (vec) {
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) {
      const float4 v = x4[i];
      acc = ms_add(ms_add(ms_add(ms_add(acc, v.x), v.y), v.z), v.w);
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc = ms_add(acc, x[i]);
  }

  const MaxSum stats = block_maxsum(acc);

  // Pass 2: normalize and write.
  const float m = stats.m, inv = 1.0f / stats.s;
  if (vec) {
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *y4 = reinterpret_cast<float4 *>(y);
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) {
      const float4 v = x4[i];
      y4[i] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv,
                          expf(v.w - m) * inv);
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) y[i] = expf(x[i] - m) * inv;
  }
}

inline void softmax_online(int rows, int cols, const float *in, float *out) {
  softmax_online_kernel<<<rows, SOFTMAX_ONLINE_BLOCK>>>(rows, cols, in, out);
}
