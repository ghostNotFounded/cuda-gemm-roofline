#pragma once
#include "../common.cuh"

__global__ void softmax_naive_kernel(int rows, int cols, const float *in, float *out) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float *x = in + (size_t)row * cols;
  float *y = out + (size_t)row * cols;

  float m = -INFINITY;
  for (int i = 0; i < cols; i++) m = fmaxf(m, x[i]);

  float s = 0.0f;
  for (int i = 0; i < cols; i++) s += expf(x[i] - m);

  const float inv = 1.0f / s;
  for (int i = 0; i < cols; i++) y[i] = expf(x[i] - m) * inv;
}

inline void softmax_naive(int rows, int cols, const float *in, float *out) {
  const int threads = 256;
  softmax_naive_kernel<<<(rows + threads - 1) / threads, threads>>>(rows, cols, in, out);
}
