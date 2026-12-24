#include <cstdio>
#include <cstdlib>

__global__ void vec_add(int n, const float *a, const float *b, float *c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

int main() {
  int n = 1000000;
  
  size_t bytes = n * sizeof(float);
  float *a = (float *)malloc(bytes);
  float *b = (float *)malloc(bytes);
  float *c = (float *)malloc(bytes);

  for (int i = 0; i < n; i++) {
    a[i] = i;
    b[i] = 2 * i;
  }

  float *d_a, *d_b, *d_c;
  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);
  cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);

  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  vec_add<<<blocks, threads>>>(n, d_a, d_b, d_c);

  cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost);
  printf("c[789] = %.1f\n", c[789]);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  free(a);
  free(b);
  free(c);

  return 0;
}
