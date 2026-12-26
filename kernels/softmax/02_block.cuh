#pragma once
#include "../common.cuh"

#define SOFTMAX_BLOCK 256

// Tree reduction over the block in shared memory; every thread gets the result.
template <typename Op>
__device__ __forceinline__ float block_reduce(float v, float *smem, Op op) {
  smem[threadIdx.x] = v;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) smem[threadIdx.x] = op(smem[threadIdx.x], smem[threadIdx.x + stride]);
    __syncthreads();
  }
  const float r = smem[0];
  __syncthreads();
  return r;
}

__global__ void softmax_block_kernel(int rows, int cols, const float *in, float *out) {
  __shared__ float smem[SOFTMAX_BLOCK];
  const float *x = in + (size_t)blockIdx.x * cols;
  float *y = out + (size_t)blockIdx.x * cols;

  float m = -INFINITY;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, x[i]);
  m = block_reduce(m, smem, [](float a, float b) { return fmaxf(a, b); });

  float s = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) s += expf(x[i] - m);
  s = block_reduce(s, smem, [](float a, float b) { return a + b; });

  const float inv = 1.0f / s;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) y[i] = expf(x[i] - m) * inv;
}

inline void softmax_block(int rows, int cols, const float *in, float *out) {
  softmax_block_kernel<<<rows, SOFTMAX_BLOCK>>>(rows, cols, in, out);
}
