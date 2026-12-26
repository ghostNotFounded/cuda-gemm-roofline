#pragma once
#include "../common.cuh"

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

__global__ void gemm_reg2d_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
  constexpr int NUM_THREADS = (BM * BN) / (TM * TN);
  constexpr int STRIDE_A = NUM_THREADS / BK;
  constexpr int STRIDE_B = NUM_THREADS / BN;

  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  const int innerRowA = threadIdx.x / BK;
  const int innerColA = threadIdx.x % BK;
  const int innerRowB = threadIdx.x / BN;
  const int innerColB = threadIdx.x % BN;

  float results[TM][TN] = {};
  float regM[TM];
  float regN[TN];

  for (int t = 0; t < K; t += BK) {
    for (int off = 0; off < BM; off += STRIDE_A) {
      const int r = innerRowA + off;
      const int aRow = blockRow + r, aCol = t + innerColA;
      As[r][innerColA] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
    }
    for (int off = 0; off < BK; off += STRIDE_B) {
      const int r = innerRowB + off;
      const int bRow = t + r, bCol = blockCol + innerColB;
      Bs[r][innerColB] = (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;
    }

    __syncthreads();

    for (int dot = 0; dot < BK; dot++) {
      for (int i = 0; i < TM; i++) {
        regM[i] = As[threadRow * TM + i][dot];
      }
      for (int j = 0; j < TN; j++) {
        regN[j] = Bs[dot][threadCol * TN + j];
      }
      for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
          results[i][j] += regM[i] * regN[j];
        }
      }
    }

    __syncthreads();
  }

  for (int i = 0; i < TM; i++) {
    const int row = blockRow + threadRow * TM + i;
    for (int j = 0; j < TN; j++) {
      const int col = blockCol + threadCol * TN + j;
      if (row < M && col < N) {
        C[row * N + col] = results[i][j];
      }
    }
  }
}

inline void gemm_reg2d(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block((BM * BN) / (TM * TN));
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_reg2d_kernel<<<grid, block>>>(M, N, K, A, B, C);
}

#undef BM
#undef BN
#undef BK
#undef TM
#undef TN
