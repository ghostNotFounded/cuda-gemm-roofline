#pragma once
#include "../common.cuh"

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

// 4 consecutive floats of a row-major rows x cols matrix starting at (r, c); zeros outside it.
// One 128-bit load when the row stride keeps it aligned (vec) and it is fully in bounds.
__device__ __forceinline__ float4 load4_or_zero(const float *p, int r, int c, int rows, int cols,
                                                bool vec) {
  if (vec && r < rows && c + 3 < cols) {
    return *reinterpret_cast<const float4 *>(&p[r * cols + c]);
  }
  float4 v;
  v.x = (r < rows && c + 0 < cols) ? p[r * cols + c + 0] : 0.0f;
  v.y = (r < rows && c + 1 < cols) ? p[r * cols + c + 1] : 0.0f;
  v.z = (r < rows && c + 2 < cols) ? p[r * cols + c + 2] : 0.0f;
  v.w = (r < rows && c + 3 < cols) ? p[r * cols + c + 3] : 0.0f;
  return v;
}

__global__ void gemm_vec_kernel(int M, int N, int K, const float *A, const float *B, float *C) {
  __shared__ __align__(16) float As[BK][BM];  // transposed: As[k][row]
  __shared__ __align__(16) float Bs[BK][BN];

  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  const int innerRowA = threadIdx.x / (BK / 4);
  const int innerColA = threadIdx.x % (BK / 4) * 4;
  const int innerRowB = threadIdx.x / (BN / 4);
  const int innerColB = threadIdx.x % (BN / 4) * 4;

  const bool vecA = K % 4 == 0;
  const bool vecB = N % 4 == 0;

  float results[TM][TN] = {};
  float regM[TM];
  float regN[TN];

  for (int t = 0; t < K; t += BK) {
    const float4 a = load4_or_zero(A, blockRow + innerRowA, t + innerColA, M, K, vecA);
    As[innerColA + 0][innerRowA] = a.x;
    As[innerColA + 1][innerRowA] = a.y;
    As[innerColA + 2][innerRowA] = a.z;
    As[innerColA + 3][innerRowA] = a.w;

    const float4 b = load4_or_zero(B, t + innerRowB, blockCol + innerColB, K, N, vecB);
    *reinterpret_cast<float4 *>(&Bs[innerRowB][innerColB]) = b;

    __syncthreads();

    for (int dot = 0; dot < BK; dot++) {
      for (int i = 0; i < TM; i++) {
        regM[i] = As[dot][threadRow * TM + i];
      }
      // Each thread's 8 columns are two groups of 4, half a tile apart, so 8 neighbouring
      // threads read 128 contiguous bytes: conflict-free 128-bit shared loads.
      for (int j = 0; j < TN / 2; j++) {
        regN[j] = Bs[dot][threadCol * 4 + j];
        regN[TN / 2 + j] = Bs[dot][BN / 2 + threadCol * 4 + j];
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
    if (row >= M) continue;
    for (int half = 0; half < 2; half++) {
      const int col = blockCol + half * (BN / 2) + threadCol * 4;
      const float *v = &results[i][half * 4];
      if (vecB && col + 3 < N) {
        *reinterpret_cast<float4 *>(&C[row * N + col]) = make_float4(v[0], v[1], v[2], v[3]);
      } else {
        for (int q = 0; q < 4; q++) {
          if (col + q < N) C[row * N + col + q] = v[q];
        }
      }
    }
  }
}

inline void gemm_vec(int M, int N, int K, const float *A, const float *B, float *C) {
  dim3 block((BM * BN) / (TM * TN));
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_vec_kernel<<<grid, block>>>(M, N, K, A, B, C);
}

#undef BM
#undef BN
#undef BK
#undef TM
#undef TN
