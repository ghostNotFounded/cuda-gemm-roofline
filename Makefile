NVCC ?= /opt/cuda/bin/nvcc
FLAGS := -O3 -std=c++17 -arch=sm_86

all: build/gemm_bench build/softmax_bench build/vec_add

build/gemm_bench: bench/gemm_bench.cu kernels/common.cuh $(wildcard kernels/gemm/*.cuh)
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -lcublas -o $@

build/softmax_bench: bench/softmax_bench.cu kernels/common.cuh $(wildcard kernels/softmax/*.cuh)
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@

build/vec_add: kernels/vec_add.cu kernels/common.cuh
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@

clean:
	rm -rf build

.PHONY: all clean
