#pragma once
#include "../common.cuh"

#define BM 64
#define BN 64
#define BK 8
#define TM 8

__global__ void gemm_reg1d_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;

  const int innerRowA = threadIdx.x / BK;
  const int innerColA = threadIdx.x % BK;
  const int innerRowB = threadIdx.x / BN;
  const int innerColB = threadIdx.x % BN;

  float results[TM] = {0.0f};

  for (int t = 0; t < K; t += BK) {
    const int aRow = blockRow + innerRowA, aCol = t + innerColA;
    const int bRow = t + innerRowB, bCol = blockCol + innerColB;
    As[innerRowA][innerColA] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
    Bs[innerRowB][innerColB] = (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;

    __syncthreads();

    for (int dot = 0; dot < BK; dot++) {
      const float b = Bs[dot][threadCol];
      for (int r = 0; r < TM; r++) {
        results[r] += As[threadRow * TM + r][dot] * b;
      }
    }

    __syncthreads();
  }

  const int col = blockCol + threadCol;
  for (int r = 0; r < TM; r++) {
    const int row = blockRow + threadRow * TM + r;
    if (row < M && col < N) {
      C[row * N + col] = results[r];
    }
  }
}

inline void gemm_reg1d(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block((BM * BN) / TM);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_reg1d_kernel<<<grid, block>>>(M, N, K, A, B, C);
}

#undef BM
#undef BN
#undef BK
#undef TM
