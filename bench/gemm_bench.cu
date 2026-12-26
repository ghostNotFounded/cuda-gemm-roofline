// GEMM benchmark: C = A * B, square M = N = K, row-major, FP32 output.
// FP32 kernels take float A/B and are compared with cuBLAS SGEMM. FP16 kernels
// (tensor cores) take half A/B, accumulate in FP32, and are compared with
// cublasGemmEx using the same FP16 inputs and FP32 compute.
//
// Usage (run from the repo root so results land in bench/results.csv):
//   ./build/gemm_bench <kernel> [size ...]     default sizes: 1024 2048 4096
//   ./build/gemm_bench list
//
// For each size: checks the kernel against cuBLAS, times it (median of
// TIMED_RUNS after warm-up), prints GFLOP/s and % of cuBLAS, appends to CSV.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "../kernels/common.cuh"
#include "../kernels/gemm/01_naive.cuh"
#include "../kernels/gemm/02_coalesced.cuh"
#include "../kernels/gemm/03_smem_tiled.cuh"
#include "../kernels/gemm/04_reg_block_1d.cuh"
#include "../kernels/gemm/05_reg_block_2d.cuh"
#include "../kernels/gemm/06_vectorized.cuh"
#include "../kernels/gemm/07_wmma.cuh"

#define CUBLAS_CHECK(call)                                                    \
  do {                                                                        \
    cublasStatus_t st_ = (call);                                              \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error at %s:%d\n  %s\n  -> %s\n", __FILE__,     \
              __LINE__, #call, cublasGetStatusString(st_));                   \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

constexpr int WARMUP_RUNS = 3;
constexpr int TIMED_RUNS = 20;
constexpr const char *CSV_PATH = "bench/results.csv";

// Every kernel exposes a launcher with this signature. All pointers are
// device pointers to row-major matrices: A is MxK, B is KxN, C is MxN.
using GemmLauncher = void (*)(int M, int N, int K, const float *A,
                              const float *B, float *C);
using GemmLauncherF16 = void (*)(int M, int N, int K, const __half *A,
                                 const __half *B, float *C);

static cublasHandle_t g_cublas;

// cuBLAS is column-major. A row-major matrix is its transpose in column-major,
// so computing C^T = B^T * A^T in column-major gives row-major C = A * B.
static void gemm_cublas(int M, int N, int K, const float *A, const float *B,
                        float *C) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                           B, N, A, K, &beta, C, N));
}

// Same layout trick; FP16 inputs, FP32 accumulate and output (tensor cores).
static void gemm_cublas_f16(int M, int N, int K, const __half *A,
                            const __half *B, float *C) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                            B, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta, C,
                            CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
}

// Exactly one of launch / launch16 is set.
struct Kernel {
  const char *name;
  GemmLauncher launch;
  GemmLauncherF16 launch16 = nullptr;
};

// Register each kernel here: {"name", f32_launcher} or {"name", nullptr, f16_launcher}.
static const Kernel KERNELS[] = {
    {"cublas", gemm_cublas},
    {"naive", gemm_naive},
    {"coalesced", gemm_coalesced},
    {"smem", gemm_smem},
    {"reg1d", gemm_reg1d},
    {"reg2d", gemm_reg2d},
    {"vec", gemm_vec},
    {"cublas_f16", nullptr, gemm_cublas_f16},
    {"wmma", nullptr, gemm_wmma},
};

static const Kernel *find_kernel(const char *name) {
  for (const Kernel &k : KERNELS)
    if (strcmp(k.name, name) == 0) return &k;
  return nullptr;
}

static float median_ms(const std::function<void()> &launch) {
  for (int i = 0; i < WARMUP_RUNS; i++) launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times(TIMED_RUNS);
  for (float &t : times) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&t, start, stop));
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  std::sort(times.begin(), times.end());
  return times[TIMED_RUNS / 2];
}

// Kernels sum in a different order than cuBLAS, so allow small float error.
// Returns the number of mismatches and writes the largest absolute error.
static size_t compare(const std::vector<float> &out,
                      const std::vector<float> &ref, float *max_err) {
  const float atol = 1e-2f, rtol = 1e-3f;
  size_t bad = 0;
  *max_err = 0.0f;
  for (size_t i = 0; i < ref.size(); i++) {
    float err = std::fabs(out[i] - ref[i]);
    if (!(err <= atol + rtol * std::fabs(ref[i]))) bad++;  // also catches NaN
    if (std::isnan(err) || err > *max_err) *max_err = err;  // NaN sticks
  }
  return bad;
}

static void append_csv(const char *kernel, int n, float ms, double gflops,
                       double pct, float max_err) {
  FILE *f = fopen(CSV_PATH, "a");
  if (!f) {
    fprintf(stderr, "warning: cannot open %s (run from the repo root)\n",
            CSV_PATH);
    return;
  }
  if (ftell(f) == 0) fprintf(f, "kernel,size,ms,gflops,pct_cublas,max_err\n");
  fprintf(f, "%s,%d,%.4f,%.1f,%.1f,%.3g\n", kernel, n, ms, gflops, pct,
          max_err);
  fclose(f);
}

int main(int argc, char **argv) {
  if (argc < 2 || strcmp(argv[1], "list") == 0) {
    printf("usage: %s <kernel> [size ...]\nkernels:", argv[0]);
    for (const Kernel &k : KERNELS) printf(" %s", k.name);
    printf("\n");
    return argc < 2;
  }
  const Kernel *kernel = find_kernel(argv[1]);
  if (!kernel) {
    fprintf(stderr, "unknown kernel '%s' (try: %s list)\n", argv[1], argv[0]);
    return 1;
  }

  std::vector<int> sizes;
  for (int i = 2; i < argc; i++) {
    int n = atoi(argv[i]);
    if (n <= 0) {
      fprintf(stderr, "bad size '%s'\n", argv[i]);
      return 1;
    }
    sizes.push_back(n);
  }
  if (sizes.empty()) sizes = {1024, 2048, 4096};

  CUBLAS_CHECK(cublasCreate(&g_cublas));

  printf("%-12s %6s %10s %10s %9s %10s\n", "kernel", "size", "ms", "GFLOP/s",
         "%cuBLAS", "max_err");
  for (int n : sizes) {
    const bool f16 = kernel->launch16 != nullptr;
    size_t elems = (size_t)n * n, bytes = elems * sizeof(float);
    size_t in_bytes = elems * (f16 ? sizeof(__half) : sizeof(float));
    std::vector<float> hA(elems), hB(elems), hC(elems), hRef(elems);
    std::mt19937 rng(42);  // reseeded per size: inputs don't depend on earlier sizes
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float &x : hA) x = dist(rng);
    for (float &x : hB) x = dist(rng);

    void *dA, *dB;
    float *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, in_bytes));
    CUDA_CHECK(cudaMalloc(&dB, in_bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMalloc(&dRef, bytes));
    if (f16) {
      std::vector<__half> hA16(elems), hB16(elems);
      for (size_t i = 0; i < elems; i++) hA16[i] = __float2half(hA[i]);
      for (size_t i = 0; i < elems; i++) hB16[i] = __float2half(hB[i]);
      CUDA_CHECK(cudaMemcpy(dA, hA16.data(), in_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dB, hB16.data(), in_bytes, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpy(dA, hA.data(), in_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dB, hB.data(), in_bytes, cudaMemcpyHostToDevice));
    }
    const float *fA = (const float *)dA, *fB = (const float *)dB;
    const __half *hA_d = (const __half *)dA, *hB_d = (const __half *)dB;
    std::function<void()> run_ref = [&] {
      f16 ? gemm_cublas_f16(n, n, n, hA_d, hB_d, dRef) : gemm_cublas(n, n, n, fA, fB, dRef);
    };
    std::function<void()> run_kernel = [&] {
      f16 ? kernel->launch16(n, n, n, hA_d, hB_d, dC) : kernel->launch(n, n, n, fA, fB, dC);
    };

    // Correctness: one run of the kernel against cuBLAS. Poison C first so a
    // kernel that writes nothing can't pass by leftover data.
    run_ref();
    CUDA_CHECK(cudaMemset(dC, 0xFF, bytes));  // all-NaN
    run_kernel();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
    float max_err;
    size_t bad = compare(hC, hRef, &max_err);
    if (bad) {
      fprintf(stderr, "FAIL %s n=%d: %zu/%zu elements wrong, max_err %.3g\n",
              kernel->name, n, bad, elems, max_err);
      return 1;
    }

    float ms = median_ms(run_kernel);
    float ref_ms = median_ms(run_ref);
    double gflops = 2.0 * n * n * n / (ms * 1e6);
    double pct = 100.0 * ref_ms / ms;
    printf("%-12s %6d %10.4f %10.1f %8.1f%% %10.3g\n", kernel->name, n, ms,
           gflops, pct, max_err);
    append_csv(kernel->name, n, ms, gflops, pct, max_err);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
  }
  CUBLAS_CHECK(cublasDestroy(g_cublas));
  return 0;
}
