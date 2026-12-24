#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: CUDA_CHECK(cudaMalloc(&p, bytes));
// After a kernel launch: CUDA_CHECK(cudaGetLastError());
#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err_ = (call);                                                \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error at %s:%d\n  %s\n  -> %s\n", __FILE__,       \
              __LINE__, #call, cudaGetErrorString(err_));                     \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)
