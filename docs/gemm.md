# GEMM: naive to tensor cores

C = A·B, square n×n, row-major FP32. Times from `bench/gemm_bench.cu` (median of 20, boost clocks),
byte counts from Nsight Compute. Roofs: 185.3 GB/s DRAM, ~3.9 TFLOP/s FP32 (cuBLAS),
ridge ≈ 21 FLOP/byte. At n = 4096 a GEMM is 2n³ = 137.4 GFLOP, and the ideal DRAM traffic
(each matrix moved once) is 3 × n² × 4 B = 201 MB.

| Step | Kernel | GFLOP/s (n=4096) | % cuBLAS | DRAM bytes | FLOP/byte |
|---|---|---|---|---|---|
| 1 | naive | 60.0 | 1.6% | 9.24 GB | 14.9 |
| 2 | coalesced | 426.9 | 11.2% | 9.81 GB | 14.0 |
| 3 | smem tiled | 548.6 | 14.6% | 9.20 GB | 14.9 |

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

## 2. Coalesced (`kernels/02_coalesced.cuh`)

Identical math; `threadIdx.x` now maps to the **column** and the grid's x-dimension covers N.
A warp is now 32 neighbouring columns of one row.

| n | ms | GFLOP/s | % cuBLAS | vs naive |
|---|---|---|---|---|
| 1024 | 6.06 | 354.4 | 9.4% | 5.9× |
| 2048 | 39.9 | 431.1 | 11.4% | 7.1× |
| 4096 | 322.0 | 426.9 | 11.2% | 7.1× |

Nsight Compute at n = 4096:

| Metric | Naive | Coalesced |
|---|---|---|
| Global load requests | 4.29 × 10⁹ | 4.29 × 10⁹ |
| Sectors per request | 16.5 | **2.5** |
| L1 sectors loaded | 70.9 × 10⁹ | 10.7 × 10⁹ |
| L1 / L2 hit rate | 99.1% / 57.4% | 95.0% / 43.6% |
| L1 throughput | 99% | 93% |
| DRAM read / write | 9.16 GB / 77 MB | 9.74 GB / 70 MB |
| DRAM bandwidth used | ~4 GB/s (2%) | ~30 GB/s (16%) |

### What changed

- Per warp and per k: A is one broadcast sector, B is 32 consecutive floats = 4 sectors.
  (1 + 4) / 2 = **2.5 sectors per request**, matching the profile exactly. 6.6× fewer sectors
  gave a 7.1× speedup.
- Every sector fetched is now fully used. In the naive kernel, A's load used 4 bytes of each
  32-byte sector; now B's load is 128 contiguous bytes and A's is a single broadcast sector.
- DRAM traffic barely changed (slightly up, as the L1 hit rate dropped from 99% to 95%), and DRAM is
  still only 16% busy. The speedup came entirely from moving fewer sectors through L1.

### What limits it now

- **Still the L1/load pipeline (93%).** The request count is unchanged: each thread still loads
  one A and one B value from global memory per k, 2 × n³ / 32 = 4.29 × 10⁹ warp requests.
  Every value of A and B is fetched from global memory n times (once per thread that needs it),
  with only the caches preventing that from reaching DRAM.

**Next:** shared-memory tiling. Each block loads a 32×32 tile of A and B into shared memory once,
then every thread reuses it 32 times, cutting global load requests by 32×.

## 3. Shared-memory tiling (`kernels/03_smem_tiled.cuh`)

Each 32×32 block computes one 32×32 tile of C. It walks along K one tile at a time: every thread
copies one element of a 32×32 tile of A and of B into shared memory, `__syncthreads()`, then runs
32 multiply-adds reading only shared memory, `__syncthreads()` again before the next tile.
Out-of-range elements are loaded as 0, so any n works.

| n | ms | GFLOP/s | % cuBLAS | vs coalesced |
|---|---|---|---|---|
| 1024 | 4.93 | 435.3 | 11.5% | 1.23× |
| 2048 | 31.4 | 547.1 | 13.7% | 1.27× |
| 4096 | 250.5 | 548.6 | 14.6% | 1.29× |

Nsight Compute at n = 4096:

| Metric | Coalesced | Smem tiled |
|---|---|---|
| Global load requests | 4.29 × 10⁹ | **1.34 × 10⁸ (32× fewer)** |
| Global sectors per request | 2.5 | 4.0 (fully coalesced) |
| Shared-memory load wavefronts | — | 3.22 × 10⁹ |
| Shared-memory bank conflicts | — | 0 |
| L1/shared throughput | 93% | 79% |
| FMA pipe active | — | 7.9% |
| DRAM read / write | 9.74 GB / 70 MB | 9.13 GB / 69 MB |
| L2 hit rate | 43.6% | 47.1% |
| Registers per thread / warps active | — | 38 / 66.7% |

### What changed

- Global load requests dropped by exactly 32×: each value of A and B is now fetched from global
  memory once per block instead of once per thread.
- **DRAM traffic barely moved (9.74 → 9.13 GB).** In step 2 the L1 cache was already providing
  much of this reuse implicitly; tiling makes it explicit and removes the request overhead, but
  each block still streams its full 32-row strip of A and 32-column strip of B (1 MB) through L2,
  and the 2 MB L2 can't hold them for the other blocks that reuse them.
- No shared-memory bank conflicts: `Bs[k][tx]` is 32 consecutive floats (one per bank),
  `As[ty][k]` is the same address for the whole warp (a broadcast).

### What limits it now

- **Shared-memory loads.** Every multiply-add still needs two shared-memory reads (`As[ty][k]`,
  `Bs[k][tx]`). The L1/shared pipe is the busiest unit (79%) while the FMA units are active only
  7.9% of the time.
- Occupancy is capped at one 1024-thread block per SM by registers (38 × 1024 = 38,912 of 65,536),
  i.e. 32 of 48 warps (66.7%).

**Next:** 1D register blocking. Each thread computes 8 outputs in a column, loads one value of B into
a register and reuses it for 8 multiply-adds, cutting shared reads per FMA from 2 to ~1.1.
