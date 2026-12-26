#pragma once
#include "../common.cuh"

__global__ void gemm_coalesced_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < M && col < N) {
    float tmp = 0.0f;
    for (int i = 0; i < K; i++) {
      tmp += A[row * K + i] * B[i * N + col];
    }

    C[row * N + col] = tmp;
  }
}

inline void gemm_coalesced(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block(32, 32);
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  gemm_coalesced_kernel<<<grid, block>>>(M, N, K, A, B, C);
}
