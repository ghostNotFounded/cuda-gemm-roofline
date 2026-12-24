# cuda-gemm-roofline

CUDA GEMM and attention kernels optimized step by step, with Nsight Compute roofline analysis vs. cuBLAS.

**Status:** work in progress. Bandwidth roof measured; GEMM kernels next.

## Hardware

NVIDIA RTX 3050 Laptop GPU (Ampere, sm_86, 4 GB GDDR6), CUDA 13.5.

| Roof | Measured | How |
|---|---|---|
| DRAM bandwidth | 185.3 GB/s (96.5% of 192 GB/s spec) | [`vec_add`](docs/vec_add.md) |
| FP32 compute | ~3.9 TFLOP/s | cuBLAS SGEMM, n = 1024–4096 |
| Ridge point | ≈ 21 FLOP/byte | |

## Progress

| Kernel | Result | Notes |
|---|---|---|
| vec_add | 185.3 GB/s, memory-bound | [docs/vec_add.md](docs/vec_add.md) |

## Layout

- `kernels/`: CUDA kernels; `common.cuh` holds the `CUDA_CHECK` error macro
- `bench/`: benchmark harness (timing, correctness vs. cuBLAS)
- `profiles/`: Nsight Compute reports (not committed) and `roofline.csv` (FLOPs, bytes, time per kernel)
- `docs/`: per-kernel notes and roofline plots

## Build and run

```sh
nvcc -O3 -arch=sm_86 kernels/vec_add.cu -o build/vec_add
./build/vec_add
sudo ncu --set full --launch-skip 3 --launch-count 1 -o profiles/vec_add ./build/vec_add
```
