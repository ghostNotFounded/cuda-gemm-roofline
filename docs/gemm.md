# GEMM: naive to tensor cores

C = A·B, square n×n, row-major FP32. Times from `bench/gemm_bench.cu` (median of 20, boost clocks),
byte counts from Nsight Compute. Roofs: 185.3 GB/s DRAM, ~3.9 TFLOP/s FP32 (cuBLAS),
ridge ≈ 21 FLOP/byte. At n = 4096 a GEMM is 2n³ = 137.4 GFLOP, and the ideal DRAM traffic
(each matrix moved once) is 3 × n² × 4 B = 201 MB.

| Step | Kernel | GFLOP/s (n=4096) | % cuBLAS | DRAM bytes | FLOP/byte |
|---|---|---|---|---|---|
| 1 | naive | 60.0 | 1.6% | 9.24 GB | 14.9 |

## 1. Naive (`kernels/01_naive.cuh`)

One thread per element of C, 32×32 blocks, `threadIdx.x` → row, `threadIdx.y` → column.
Each thread runs the full K-loop: `tmp += A[row*K + i] * B[i*N + col]`.

| n | ms | GFLOP/s | % cuBLAS |
|---|---|---|---|
| 1024 | 35.7 | 60.2 | 1.3% |
| 2048 | 283.1 | 60.7 | 1.5% |
| 4096 | 2288.9 | 60.0 | 1.6% |

Nsight Compute at n = 4096:

| Metric | Value |
|---|---|
| DRAM read / write | 9.16 GB / 77 MB (46× the 201 MB ideal) |
| DRAM bandwidth actually used | 9.24 GB ÷ 2.29 s ≈ 4 GB/s (2% of the roof) |
| L1 hit rate / L2 hit rate | 99.1% / 57.4% |
| Global load requests | 4.29 × 10⁹ |
| Sectors per request | 16.5 (a fully coalesced warp load is 4) |
| Memory-unit throughput | 99% of peak |
| SM (compute) throughput | 12% of peak |

### What limits it

- **Not DRAM.** At 14.9 FLOP/byte the DRAM roof would allow ~2.7 TFLOP/s; the kernel reaches 60 GFLOP/s
  and uses only 2% of DRAM bandwidth. The L1 cache absorbs almost all re-reads (99% hit rate).
- **The L1/load pipeline is saturated (99%) by uncoalesced loads.** A warp is 32 consecutive
  `threadIdx.x`, i.e. 32 *different rows*:
  - `A[row*K + i]`: 32 rows, K floats apart → 32 separate 32-byte sectors per load.
  - `B[i*N + col]`: same `col` for the whole warp → 1 sector, broadcast.
  - Average (32 + 1) / 2 = **16.5 sectors per request**, matching the profile exactly. Each sector
    carries 32 bytes but the warp uses 4 of them from each.
- The DRAM roofline alone is misleading here: the point sits well below the roof because the
  bottleneck is a level closer to the SMs.

**Next:** map `threadIdx.x` to columns so a warp reads 32 consecutive floats of B (4 sectors) and one
broadcast value of A (1 sector).
