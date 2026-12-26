# cuda-gemm-roofline

CUDA GEMM and attention kernels optimized step by step, with Nsight Compute roofline analysis vs. cuBLAS.

**Status:** work in progress. FP32 GEMM at 85.8% of cuBLAS (step 6); tensor-core GEMM at 75.0% of cuBLAS FP16 (step 7); softmax next.

## Hardware

NVIDIA RTX 3050 Laptop GPU (Ampere, sm_86, 4 GB GDDR6), CUDA 13.5.

| Roof | Measured | How |
|---|---|---|
| DRAM bandwidth | 185.3 GB/s (96.5% of 192 GB/s spec) | [`vec_add`](docs/vec_add.md) |
| FP32 compute | ~3.9 TFLOP/s | cuBLAS SGEMM, n = 1024–4096 |
| FP16 tensor cores (FP32 acc) | ~14.1 TFLOP/s | cuBLAS `cublasGemmEx`, n = 4096 |
| Ridge point | ≈ 21 FLOP/byte (FP32), ≈ 76 FLOP/byte (FP16 tensor) | |

## Roofline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roofline-dark.png">
  <img alt="Roofline: FP32 GEMM steps 1-6 climb from 60 GFLOP/s at 14.9 FLOP/byte to 3260 GFLOP/s at 60 FLOP/byte, next to cuBLAS at 3800 GFLOP/s; the tensor-core step 7 reaches 10600 GFLOP/s at 117 FLOP/byte under a 14.1 TFLOP/s FP16 roof set by cuBLAS FP16; vec_add sits on the DRAM slope" src="docs/roofline.png">
</picture>

Points come from `profiles/roofline.csv` (FLOPs and DRAM bytes from Nsight Compute, time from the bench).
Regenerate with `python3 bench/plot_roofline.py`.

## Progress

| Kernel | Result | Notes |
|---|---|---|
| vec_add | 185.3 GB/s, memory-bound | [docs/vec_add.md](docs/vec_add.md) |
| GEMM 1: naive | 60.0 GFLOP/s, 1.6% of cuBLAS (n=4096); bound by uncoalesced loads in L1 | [docs/gemm.md](docs/gemm.md#1-naive-kernelsgemm01_naivecuh) |
| GEMM 2: coalesced | 426.9 GFLOP/s, 11.2% of cuBLAS (n=4096), 7.1× naive; still L1-bound | [docs/gemm.md](docs/gemm.md#2-coalesced-kernelsgemm02_coalescedcuh) |
| GEMM 3: smem tiled | 548.6 GFLOP/s, 14.6% of cuBLAS (n=4096), 1.29× coalesced; bound by shared-memory loads | [docs/gemm.md](docs/gemm.md#3-shared-memory-tiling-kernelsgemm03_smem_tiledcuh) |
| GEMM 4: 1D register blocking | 1621.8 GFLOP/s, 42.5% of cuBLAS (n=4096), 2.96× smem; past the DRAM ridge (29.7 FLOP/byte), bound by shared-memory loads | [docs/gemm.md](docs/gemm.md#4-1d-register-blocking-kernelsgemm04_reg_block_1dcuh) |
| GEMM 5: 2D register blocking | 2685.5 GFLOP/s, 70.9% of cuBLAS (n=4096), 1.66× 1D; 58.5 FLOP/byte, bound by shared-memory bank conflicts | [docs/gemm.md](docs/gemm.md#5-2d-register-blocking-kernelsgemm05_reg_block_2dcuh) |
| GEMM 6: vectorized, transposed A | 3259.9 GFLOP/s, 85.8% of cuBLAS (n=4096), 1.21× 2D; zero shared-load bank conflicts | [docs/gemm.md](docs/gemm.md#6-vectorized-loads-transposed-a-tile-kernelsgemm06_vectorizedcuh) |
| GEMM 7: tensor cores (WMMA) | **10600.9 GFLOP/s, 75.0% of cuBLAS FP16** (n=4096), 3.25× step 6; 117 FLOP/byte, bound by unpipelined global loads | [docs/gemm.md](docs/gemm.md#7-tensor-cores-with-wmma-kernelsgemm07_wmmacuh) |

## Layout

- `kernels/`: `common.cuh` (the `CUDA_CHECK` error macro), `vec_add.cu`, and one folder per kernel family: `gemm/`
- `bench/`: benchmark harness (timing, correctness vs. cuBLAS)
- `profiles/`: Nsight Compute reports (not committed) and `roofline.csv` (FLOPs, bytes, time per kernel)
- `docs/`: per-kernel notes and roofline plots

## Build and run

`make` builds everything into `build/` (uses `/opt/cuda/bin/nvcc`; override with `make NVCC=nvcc`).
Benchmark on AC power: on battery the GPU clocks down and timings are meaningless.

```sh
make build/vec_add
./build/vec_add
ncu --set full --launch-skip 3 --launch-count 1 -o profiles/vec_add ./build/vec_add
```

### GEMM bench

`bench/gemm_bench.cu` runs one kernel on square row-major FP32 matrices (C = A·B), checks it
against cuBLAS, times it (3 warm-ups, median of 20, CUDA events) and appends
`kernel,size,ms,gflops,pct_cublas,max_err` to `bench/results.csv`. Run it from the repo root.

```sh
make build/gemm_bench
./build/gemm_bench list               # available kernels
./build/gemm_bench <kernel> [n ...]   # default n = 1024 2048 4096
```

To add a kernel: write a launcher `void f(int M, int N, int K, const float *A, const float *B, float *C)`
in a header under `kernels/gemm/`, `#include` it in the bench and add `{"name", f}` to `KERNELS`.
FP16-input kernels (tensor cores) take `const __half *A, *B` and register as `{"name", nullptr, f}`;
they are checked and timed against `cublas_f16` instead of `cublas`.

Profile a single launch (run from `build/` so ncu-slowed timings don't land in `results.csv`):

```sh
cd build && ncu --set full -k regex:<kernel> --launch-count 1 --kill on \
  -o ../profiles/<name> ./gemm_bench <kernel> 2048; cd ..
```
