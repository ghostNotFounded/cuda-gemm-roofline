#pragma once
#include "../common.cuh"

#define TILE 32

__global__ void gemm_smem_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float tmp = 0.0f;

  for (int t = 0; t < K; t += TILE) {
    As[ty][tx] = (row < M && t + tx < K) ? A[row * K + (t + tx)] : 0.0f;
    Bs[ty][tx] = (t + ty < K && col < N) ? B[(t + ty) * N + col] : 0.0f;

    __syncthreads();

    for (int k = 0; k < TILE; k++) {
      tmp += As[ty][k] * Bs[k][tx];
    }

    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = tmp;
  }
}

inline void gemm_smem(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block(TILE, TILE);
  dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
  gemm_smem_kernel<<<grid, block>>>(M, N, K, A, B, C);
}
