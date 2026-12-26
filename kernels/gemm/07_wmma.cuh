#pragma once
#include <cuda_fp16.h>
#include <mma.h>

#include "../common.cuh"

namespace wmma_gemm {
constexpr int BM = 128, BN = 128, BK = 32;           // block tile of C, K step
constexpr int WM = 64, WN = 32;                      // warp tile of C
constexpr int WARPS_M = BM / WM, WARPS_N = BN / WN;  // 2 x 4 = 8 warps
constexpr int THREADS = WARPS_M * WARPS_N * 32;      // 256
constexpr int FM = WM / 16, FN = WN / 16;            // 4 x 2 fragments per warp
// 8 halves of padding per row: keeps rows 16-byte aligned for vector stores and
// staggers rows across shared-memory banks for the fragment loads.
constexpr int LDA = BK + 8, LDB = BN + 8;
}  // namespace wmma_gemm

// 8 consecutive halves of a row-major rows x cols matrix starting at (r, c); zeros outside it.
// One 128-bit load when the row stride keeps it aligned (vec) and it is fully in bounds.
__device__ __forceinline__ void load8_or_zero(__half *dst, const __half *p, int r, int c,
                                              int rows, int cols, bool vec) {
  if (vec && r < rows && c + 7 < cols) {
    *reinterpret_cast<int4 *>(dst) = *reinterpret_cast<const int4 *>(&p[(size_t)r * cols + c]);
    return;
  }
  for (int q = 0; q < 8; q++) {
    dst[q] = (r < rows && c + q < cols) ? p[(size_t)r * cols + c + q] : __float2half(0.0f);
  }
}

__global__ void __launch_bounds__(wmma_gemm::THREADS)
    gemm_wmma_kernel(int M, int N, int K, const __half *A, const __half *B, float *C) {
  using namespace wmma_gemm;
  using namespace nvcuda;

  __shared__ __align__(32) __half As[BM][LDA];
  __shared__ __align__(32) __half Bs[BK][LDB];
  __shared__ __align__(32) float stage[WARPS_M * WARPS_N][16 * 16];  // edge tiles only

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int warpM = warp / WARPS_N;
  const int warpN = warp % WARPS_N;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;
  const bool vecA = K % 8 == 0;
  const bool vecB = N % 8 == 0;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[FM];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[FN];
  for (int i = 0; i < FM; i++) {
    for (int j = 0; j < FN; j++) {
      wmma::fill_fragment(acc[i][j], 0.0f);
    }
  }

  for (int t = 0; t < K; t += BK) {
    for (int id = threadIdx.x; id < BM * BK / 8; id += THREADS) {
      const int r = id / (BK / 8), c = id % (BK / 8) * 8;
      load8_or_zero(&As[r][c], A, blockRow + r, t + c, M, K, vecA);
    }
    for (int id = threadIdx.x; id < BK * BN / 8; id += THREADS) {
      const int r = id / (BN / 8), c = id % (BN / 8) * 8;
      load8_or_zero(&Bs[r][c], B, t + r, blockCol + c, K, N, vecB);
    }

    __syncthreads();

    for (int kk = 0; kk < BK; kk += 16) {
      for (int i = 0; i < FM; i++) {
        wmma::load_matrix_sync(a[i], &As[warpM * WM + i * 16][kk], LDA);
      }
      for (int j = 0; j < FN; j++) {
        wmma::load_matrix_sync(b[j], &Bs[kk][warpN * WN + j * 16], LDB);
      }
      for (int i = 0; i < FM; i++) {
        for (int j = 0; j < FN; j++) {
          wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
      }
    }

    __syncthreads();
  }

  for (int i = 0; i < FM; i++) {
    for (int j = 0; j < FN; j++) {
      const int r0 = blockRow + warpM * WM + i * 16;
      const int c0 = blockCol + warpN * WN + j * 16;
      if (r0 + 16 <= M && c0 + 16 <= N && N % 4 == 0) {
        wmma::store_matrix_sync(&C[(size_t)r0 * N + c0], acc[i][j], N, wmma::mem_row_major);
      } else {
        // Partial tile at the matrix edge: stage in shared memory, write only in-bounds elements.
        wmma::store_matrix_sync(stage[warp], acc[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 16 * 16; e += 32) {
          const int r = r0 + e / 16, c = c0 + e % 16;
          if (r < M && c < N) C[(size_t)r * N + c] = stage[warp][e];
        }
        __syncwarp();
      }
    }
  }
}

inline void gemm_wmma(int M, int N, int K, const __half *A, const __half *B, float *C) {
  using namespace wmma_gemm;
  dim3 block(THREADS);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_wmma_kernel<<<grid, block>>>(M, N, K, A, B, C);
}
