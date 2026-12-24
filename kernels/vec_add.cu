#include <cstdio>
#include <cstdlib>
#include <algorithm>

#include "common.cuh"

__global__ void vec_add(int n, const float *a, const float *b, float *c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

int main() {
  int n = 1 << 26;
  
  size_t bytes = n * sizeof(float);
  float *a = (float *)malloc(bytes);
  float *b = (float *)malloc(bytes);
  float *c = (float *)malloc(bytes);

  for (int i = 0; i < n; i++) {
    a[i] = i;
    b[i] = 2 * i;
  }

  float *d_a, *d_b, *d_c;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));

  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  for (int r = 0; r < 3; r++) vec_add<<<blocks, threads>>>(n, d_a, d_b, d_c);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  const int RUNS = 20;
  float times[RUNS];
  for (int r = 0; r < RUNS; r++) {
    CUDA_CHECK(cudaEventRecord(start));
    vec_add<<<blocks, threads>>>(n, d_a, d_b, d_c);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&times[r], start, stop));
  }
  std::sort(times, times + RUNS);
  float ms = times[RUNS / 2];

  CUDA_CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));

  for (int i = 0; i < n; i++) {
    if (c[i] != a[i] + b[i]) {
      printf("c[%d] = %.1f != %.1f", i, c[i], a[i] + b[i]);
      return 1;
    }
  }
  printf("Passed!\n");

  double gb = 3.0 * bytes / 1e9;
  printf("%.3f ms, %.1f GB/s\n", ms, gb / (ms / 1e3));

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  free(a);
  free(b);
  free(c);

  return 0;
}
