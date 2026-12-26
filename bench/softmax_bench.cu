// Row-wise softmax benchmark: out[r][c] = exp(in[r][c] - max_r) / sum_r, FP32.
//
// Usage (run from the repo root so results land in bench/softmax_results.csv):
//   ./build/softmax_bench <kernel> [ROWSxCOLS ...]   default: 4096x1024 4096x4096 4096x16384
//   ./build/softmax_bench list
//
// Softmax is memory-bound, so the metric is effective bandwidth: the ideal
// traffic (read the input once, write the output once) divided by the time,
// reported as GB/s and as % of the 185.3 GB/s measured with vec_add.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "../kernels/common.cuh"
#include "../kernels/softmax/01_naive.cuh"
#include "../kernels/softmax/02_block.cuh"
#include "../kernels/softmax/03_online.cuh"
#include "../kernels/softmax/04_cached.cuh"

constexpr int WARMUP_RUNS = 3;
constexpr int TIMED_RUNS = 20;
constexpr double PEAK_GBS = 185.3;
constexpr const char *CSV_PATH = "bench/softmax_results.csv";

using SoftmaxLauncher = void (*)(int rows, int cols, const float *in, float *out);

struct Kernel {
  const char *name;
  SoftmaxLauncher launch;
};

static const Kernel KERNELS[] = {
    {"naive", softmax_naive},
    {"block", softmax_block},
    {"online", softmax_online},
    {"cached", softmax_cached},
};

static const Kernel *find_kernel(const char *name) {
  for (const Kernel &k : KERNELS)
    if (strcmp(k.name, name) == 0) return &k;
  return nullptr;
}

static float median_ms(const Kernel &k, int rows, int cols, const float *in, float *out) {
  for (int i = 0; i < WARMUP_RUNS; i++) k.launch(rows, cols, in, out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times(TIMED_RUNS);
  for (float &t : times) {
    CUDA_CHECK(cudaEventRecord(start));
    k.launch(rows, cols, in, out);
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

// Reference in double precision on the CPU.
static void softmax_ref(int rows, int cols, const std::vector<float> &in, std::vector<float> &out) {
  for (int r = 0; r < rows; r++) {
    const float *x = &in[(size_t)r * cols];
    double m = -INFINITY, s = 0.0;
    for (int c = 0; c < cols; c++) m = std::max(m, (double)x[c]);
    for (int c = 0; c < cols; c++) s += std::exp(x[c] - m);
    for (int c = 0; c < cols; c++) out[(size_t)r * cols + c] = (float)(std::exp(x[c] - m) / s);
  }
}

static size_t compare(const std::vector<float> &out, const std::vector<float> &ref, float *max_err) {
  const float atol = 1e-7f, rtol = 1e-4f;
  size_t bad = 0;
  *max_err = 0.0f;
  for (size_t i = 0; i < ref.size(); i++) {
    const float err = std::fabs(out[i] - ref[i]);
    if (!(err <= atol + rtol * std::fabs(ref[i]))) bad++;  // also catches NaN
    if (std::isnan(err) || err > *max_err) *max_err = err;
  }
  return bad;
}

static void append_csv(const char *kernel, int rows, int cols, float ms, double gbs, double pct,
                       float max_err) {
  FILE *f = fopen(CSV_PATH, "a");
  if (!f) {
    fprintf(stderr, "warning: cannot open %s (run from the repo root)\n", CSV_PATH);
    return;
  }
  if (ftell(f) == 0) fprintf(f, "kernel,rows,cols,ms,gbs,pct_peak,max_err\n");
  fprintf(f, "%s,%d,%d,%.4f,%.1f,%.1f,%.3g\n", kernel, rows, cols, ms, gbs, pct, max_err);
  fclose(f);
}

int main(int argc, char **argv) {
  if (argc < 2 || strcmp(argv[1], "list") == 0) {
    printf("usage: %s <kernel> [ROWSxCOLS ...]\nkernels:", argv[0]);
    for (const Kernel &k : KERNELS) printf(" %s", k.name);
    printf("\n");
    return argc < 2;
  }
  const Kernel *kernel = find_kernel(argv[1]);
  if (!kernel) {
    fprintf(stderr, "unknown kernel '%s' (try: %s list)\n", argv[1], argv[0]);
    return 1;
  }

  std::vector<std::pair<int, int>> shapes;
  for (int i = 2; i < argc; i++) {
    int r = 0, c = 0;
    if (sscanf(argv[i], "%dx%d", &r, &c) != 2 || r <= 0 || c <= 0) {
      fprintf(stderr, "bad shape '%s' (want ROWSxCOLS)\n", argv[i]);
      return 1;
    }
    shapes.push_back({r, c});
  }
  if (shapes.empty()) shapes = {{4096, 1024}, {4096, 4096}, {4096, 16384}};

  printf("%-8s %6s %6s %10s %8s %7s %10s\n", "kernel", "rows", "cols", "ms", "GB/s", "%peak",
         "max_err");
  for (auto [rows, cols] : shapes) {
    const size_t elems = (size_t)rows * cols, bytes = elems * sizeof(float);
    std::vector<float> hIn(elems), hOut(elems), hRef(elems);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    for (float &v : hIn) v = dist(rng);
    softmax_ref(rows, cols, hIn, hRef);

    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    CUDA_CHECK(cudaMemcpy(dIn, hIn.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dOut, 0xFF, bytes));  // all-NaN, so unwritten outputs fail

    kernel->launch(rows, cols, dIn, dOut);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOut, bytes, cudaMemcpyDeviceToHost));
    float max_err;
    const size_t bad = compare(hOut, hRef, &max_err);
    if (bad) {
      fprintf(stderr, "FAIL %s %dx%d: %zu/%zu elements wrong, max_err %.3g\n", kernel->name, rows,
              cols, bad, elems, max_err);
      return 1;
    }

    const float ms = median_ms(*kernel, rows, cols, dIn, dOut);
    const double gbs = 2.0 * bytes / (ms * 1e6);
    const double pct = 100.0 * gbs / PEAK_GBS;
    printf("%-8s %6d %6d %10.4f %8.1f %6.1f%% %10.3g\n", kernel->name, rows, cols, ms, gbs, pct,
           max_err);
    append_csv(kernel->name, rows, cols, ms, gbs, pct, max_err);

    CUDA_CHECK(cudaFree(dIn));
    CUDA_CHECK(cudaFree(dOut));
  }
  return 0;
}
