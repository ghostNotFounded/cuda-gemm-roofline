# GEMM: naive to tensor cores

C = A·B, square n×n, row-major FP32. Times from `bench/gemm_bench.cu` (median of 20, boost clocks),
byte counts from Nsight Compute. Roofs: 185.3 GB/s DRAM, ~3.9 TFLOP/s FP32 (cuBLAS),
ridge ≈ 21 FLOP/byte (plot: [roofline.png](roofline.png)). At n = 4096 a GEMM is 2n³ = 137.4 GFLOP, and the ideal DRAM traffic
(each matrix moved once) is 3 × n² × 4 B = 201 MB.

| Step | Kernel | GFLOP/s (n=4096) | % cuBLAS | DRAM bytes | FLOP/byte |
|---|---|---|---|---|---|
| 1 | naive | 60.0 | 1.6% | 9.24 GB | 14.9 |
| 2 | coalesced | 426.9 | 11.2% | 9.81 GB | 14.0 |
| 3 | smem tiled | 548.6 | 14.6% | 9.20 GB | 14.9 |
| 4 | 1D register blocking | 1621.8 | 42.5% | 4.63 GB | 29.7 |
| 5 | 2D register blocking | 2685.5 | 70.9% | 2.35 GB | 58.5 |
| 6 | vectorized, transposed A | 3259.9 | 85.8% | 2.28 GB | 60.2 |
| 7 | tensor cores (WMMA, FP16 in / FP32 acc) | 10600.9 | 75.0% of cuBLAS FP16 | 1.17 GB | 117.0 |

Steps 1–6 are FP32 and compared with cuBLAS SGEMM (3.80 TFLOP/s at n = 4096). Step 7 takes FP16
inputs, so it is compared with cuBLAS on the same FP16 inputs (`cublasGemmEx`, FP32 compute,
14.1 TFLOP/s at n = 4096): a different, ~3.7× higher roof.

## 1. Naive (`kernels/gemm/01_naive.cuh`)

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

## 2. Coalesced (`kernels/gemm/02_coalesced.cuh`)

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

## 3. Shared-memory tiling (`kernels/gemm/03_smem_tiled.cuh`)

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

## 4. 1D register blocking (`kernels/gemm/04_reg_block_1d.cuh`)

Block tile of C grows to 64×64 (`BM`×`BN`) and the K step shrinks to 8 (`BK`). Each of the 512 threads
(1D block) computes **8 outputs stacked in one column** (`TM`), held in a `results[8]` register array.
Shared tiles are 64×8 of A and 8×64 of B; each thread loads one element of each.

Inner loop: for each of the 8 values of `dot`, read `Bs[dot][threadCol]` once into a register and
reuse it for 8 multiply-adds (one per output row). The 512 threads are laid out three ways: 8×64 for
outputs, 64×8 for loading A, 8×64 for loading B (row = `tid / width`, column = `tid % width`, which keeps
consecutive threads on consecutive columns).

| n | ms | GFLOP/s | % cuBLAS | vs smem |
|---|---|---|---|---|
| 1024 | 1.58 | 1359.1 | 36.2% | 3.1× |
| 2048 | 10.6 | 1617.9 | 39.9% | 3.0× |
| 4096 | 84.7 | 1621.8 | 42.5% | 2.96× |

Nsight Compute at n = 4096:

| Metric | Smem tiled | 1D reg blocking |
|---|---|---|
| Global load requests | 1.34 × 10⁸ | 6.71 × 10⁷ (2× fewer) |
| Shared-memory load wavefronts | 3.22 × 10⁹ | 1.34 × 10⁹ (2.4× fewer) |
| Shared-memory bank conflicts | 0 | 76,909 (~0.006%, negligible) |
| L1/shared (LSU) pipe | 79% | 80% |
| FMA pipe active | 7.9% | **23.8%** |
| DRAM read / write | 9.13 GB / 69 MB | **4.56 GB / 68 MB** |
| Arithmetic intensity (DRAM) | 14.9 FLOP/byte | **29.7 FLOP/byte** |
| Registers per thread | 38 | 56 |
| Blocks per SM (limit) / warps active | 1 (registers) / 66.7% | 2 (registers) / 66.5% |
| Local-memory spills | — | 0 bytes |

### What changed

- **Shared reads per FMA: 2 → 1.125.** Per `dot`, a thread reads 1 B value + 8 A values for
  8 multiply-adds. The FMA pipe went from 7.9% to 23.8% busy.
- **DRAM traffic halved (9.20 → 4.63 GB).** A 64×64 tile with K step 8 loads 1024 floats per
  32,768 multiply-adds (32 FMA per float), versus 2048 floats in step 3 (16 FMA per float).
- **Crossed the ridge point.** At 29.7 FLOP/byte the kernel is now right of the 21 FLOP/byte ridge:
  DRAM bandwidth alone would allow the full 3.9 TFLOP/s. Any remaining limit is on-chip.
- Bank behaviour: `Bs[dot][threadCol]` is 32 consecutive floats, `As[threadRow*8 + r][dot]` is a
  broadcast (a warp shares `threadRow`), so loads stay essentially conflict-free.
- `results[8]` stays in registers (0 bytes spilled) because `TM` is a compile-time constant and the
  `r` loops fully unroll.

### What limits it now

- **Still shared-memory load instructions (LSU pipe 80%).** Each A value read from shared memory is
  used for only one multiply-add; only B is reused from a register.
- Occupancy: 56 registers × 512 threads per block allows 2 blocks per SM (1024 threads, 66.5% of the
  1536-thread limit). Shared memory (4 KB per block) and the warp limit would allow 3.

**Next:** 2D register blocking. Each thread computes an 8×8 square of outputs, loading 8 values of A
and 8 of B into registers per `dot` for 64 multiply-adds: 0.25 shared reads per FMA.

## 5. 2D register blocking (`kernels/gemm/05_reg_block_2d.cuh`)

Block tile of C: 128×128, K step 8. Each of the 256 threads computes an **8×8 square** of outputs
(`TM`×`TN`) held in `results[8][8]`. Shared tiles are 128×8 of A and 8×128 of B (1024 floats each), so each
thread loads 4 elements of each per K step, striding by `NUM_THREADS / width` rows.

Inner loop, per `dot`: copy 8 values of A (`As[threadRow*8 + i][dot]`) into `regM[8]` and 8 values of B
(`Bs[dot][threadCol*8 + j]`) into `regN[8]`, then do the 64-FMA outer product
`results[i][j] += regM[i] * regN[j]` entirely from registers.

| n | ms | GFLOP/s | % cuBLAS | vs 1D |
|---|---|---|---|---|
| 1024 | 0.977 | 2198.3 | 58.4% | 1.62× |
| 2048 | 6.56 | 2618.6 | 64.8% | 1.62× |
| 4096 | 51.2 | 2685.5 | 70.9% | 1.66× |

Nsight Compute at n = 4096:

| Metric | 1D reg blocking | 2D reg blocking |
|---|---|---|
| Global load requests | 6.71 × 10⁷ | 3.36 × 10⁷ (2× fewer) |
| Shared-memory load wavefronts | 1.34 × 10⁹ | 1.07 × 10⁹ |
| Of which bank-conflict extra passes | ~0 | **5.37 × 10⁸ (50%)** |
| FMA pipe active | 23.8% | **42.2%** |
| DRAM read / write | 4.56 GB / 68 MB | **2.28 GB / 67 MB** |
| Arithmetic intensity (DRAM) | 29.7 FLOP/byte | **58.5 FLOP/byte** |
| Registers per thread | 56 | 95 (0 spills) |
| Blocks per SM (limit) / warps active | 2 (registers) / 66.5% | 2 (registers) / **33.1%** |
| Top stall reason | — | short scoreboard (waiting on shared-memory loads) |

### What changed

- **Shared reads per FMA: 1.125 → 0.25.** Per `dot` a thread reads 8 + 8 = 16 values for 64 FMAs.
  The FMA pipe went from 23.8% to 42.2% busy.
- **DRAM traffic halved again (4.63 → 2.35 GB).** The 128×128 tile does 64 FMAs per float loaded from
  global memory, up from 32. Arithmetic intensity is now 58.5 FLOP/byte, almost 3× the ridge.
- `results[8][8]` stays in registers (0 bytes spilled), but 95 registers per thread limit the SM to
  2 blocks = 16 warps (33% occupancy). The kernel is fast despite low occupancy because each thread has
  64 independent FMAs to issue: instruction-level parallelism replaces thread-level parallelism.

### What limits it now: shared-memory bank conflicts

Per-instruction (SASS) breakdown of shared-memory loads:

| Load | SASS | Executed | Wavefronts | Extra (conflict) | Conflict |
|---|---|---|---|---|---|
| A: `As[threadRow*8 + i][dot]`, 8 per `dot` | `LDS` (32-bit) | 2.68 × 10⁸ | 5.37 × 10⁸ | 2.68 × 10⁸ | 2-way |
| B: `Bs[dot][threadCol*8 + j]`, 8 per `dot` | 2 × `LDS.128` (compiler vectorized) | 6.71 × 10⁷ | 5.37 × 10⁸ | 2.68 × 10⁸ | 2× ideal |

- **A, 2-way.** A warp spans two values of `threadRow` (16 threads each). Their addresses are
  8 rows × 8 floats = 64 floats apart, and 64 is a multiple of 32, so both land in the same bank.
- **B, 2× the ideal.** The compiler merged the 8 contiguous B reads into two 128-bit loads, but the 16
  threads of a row are 8 floats (32 bytes) apart, so the 128-bit accesses overlap banks and take twice
  the minimum number of passes.
- Half of all shared-memory work is conflict replay; warps mostly stall waiting on shared loads.

**Next:** vectorized loads with a transposed A tile. Storing A transposed in shared memory
(`As[dot][row]`) makes the A reads contiguous like B's, so both can use `float4` loads, and using
`float4` for the global loads cuts load instructions 4×.

## 6. Vectorized loads, transposed A tile (`kernels/gemm/06_vectorized.cuh`)

Same 128×128 block tile, K step 8 and 8×8 outputs per thread as step 5. Three changes, all aimed at
the bank conflicts and instruction count found in step 5:

1. **`float4` global loads and stores.** Each thread loads its whole share of each tile with one
   128-bit load (A: 4 consecutive K values of one row; B: 4 consecutive columns). The C write is
   also `float4`. Falls back to scalar loads with zero-fill when K or N isn't a multiple of 4
   (unaligned rows) or the 4 floats straddle the matrix edge.
2. **A stored transposed in shared memory (`As[k][row]`).** The 4 values from the `float4` are
   scattered into 4 rows of `As`. The inner loop's `regM[i] = As[dot][threadRow*8 + i]` is then 8
   contiguous floats: two conflict-free 128-bit loads, broadcast to the 16 threads sharing
   `threadRow`.
3. **Split column ownership for B.** Each thread's 8 columns are two groups of 4, half a tile apart
   (`threadCol*4` and `64 + threadCol*4`). The 8 threads served in one 128-bit shared-memory phase now
   read 128 contiguous bytes instead of 8 strided 16-byte chunks.

| n | ms | GFLOP/s | % cuBLAS | vs 2D |
|---|---|---|---|---|
| 1024 | 0.763 | 2815.0 | 74.6% | 1.28× |
| 2048 | 5.86 | 2933.8 | 73.3% | 1.12× |
| 4096 | 42.2 | 3259.9 | **85.8%** | 1.21× |

Correct for n = 1, 2, 3, 5, 127–132, 300, 1001 (both the vector path and the scalar fallback).

Nsight Compute at n = 4096:

| Metric | 2D reg blocking | Vectorized |
|---|---|---|
| Global load requests | 3.36 × 10⁷ | **8.39 × 10⁶ (4× fewer, all `LDG.E.128`)** |
| Shared load instructions | 3.36 × 10⁸ | 1.34 × 10⁸ (all `LDS.128`) |
| Shared load wavefronts | 1.07 × 10⁹ | 4.03 × 10⁸ |
| Shared **load** bank conflicts | 5.37 × 10⁸ (50%) | **0** |
| Shared store bank conflicts | — | 1.68 × 10⁷ (2-way, transposed A stores) |
| LSU pipe | 58% | 28% |
| FMA pipe active | 42.2% | 47.5% |
| DRAM read / write | 2.28 GB / 67 MB | 2.22 GB / 67 MB |
| Arithmetic intensity (DRAM) | 58.5 FLOP/byte | 60.2 FLOP/byte |
| Registers per thread / warps active | 95 / 33% | 93 / 33% |
| Top stalls (per issued instruction) | short scoreboard 2.74 | not selected 1.93, long scoreboard 1.35 |

### What changed

- **Shared-load bank conflicts eliminated.** Every shared load is now a conflict-free 128-bit `LDS.128`.
  The only remaining conflicts are 2-way on the 4 scalar stores that transpose A (two threads with the
  same row but different K offsets hit the same bank); stores are 1/24 of shared traffic, so this is
  minor.
- **Load/store instructions cut ~4×** (LSU pipe 58% → 28%). The scalar fallbacks never execute at
  aligned sizes (0 executions in the profile).
- The dominant stall moved from *short scoreboard* (waiting for shared memory) to *not selected*
  (warps ready but another warp was issuing) and *long scoreboard* (waiting for the global loads).

### What limits it now

- **Exposed global-load latency.** Each K step loads the next tiles and immediately waits at
  `__syncthreads()`; with only 16 warps per SM there is little other work to hide that latency behind.
  Double buffering (two sets of shared tiles: load step t+1 while computing step t, ideally with
  Ampere's asynchronous `cp.async` copies) is the standard fix.
- **Instruction issue.** Issue slots are 57% busy and *not selected* is the top stall, so the SM is
  close to issuing as fast as it can; the FFMA stream itself is the bulk of the work.
- The 3.9 TFLOP/s ceiling is what cuBLAS reaches on this laptop GPU, not the theoretical FP32 peak;
  at 85.8% the remaining gap to cuBLAS is mostly latency hiding and warp-level tiling.

## 7. Tensor cores with WMMA (`kernels/gemm/07_wmma.cuh`)

Same blocking idea as step 6, but the inner product runs on tensor cores. Through the WMMA API
(`nvcuda::wmma`) a whole warp computes a 16×16×16 tile, `D = A·B + C`, in one `mma_sync`: FP16
A and B, FP32 accumulator. That is 4096 multiply-adds per warp-instruction, against 32 for an FFMA.

| Level | Size |
|---|---|
| Block tile of C | 128 × 128, 256 threads = 8 warps (2 × 4) |
| K step | 32 (two 16-wide `mma` steps) |
| Warp tile of C | 64 × 32 = 4 × 2 accumulator fragments (16 × 16 FP32 each) |

Per K step: each thread copies 2 × 8 halves of A and of B into shared memory with 128-bit loads
(scalar zero-fill at edges or when K, N aren't multiples of 8). Then, for each 16-wide slice, each
warp loads 4 A fragments and 2 B fragments and issues 4 × 2 = 8 `mma_sync`. Each A fragment is
reused twice and each B fragment four times from registers, the same reuse as 2D register blocking.
Shared rows are padded by 8 halves (`LDA = 40`, `LDB = 136`) so rows stay 16-byte aligned and the
fragment loads spread across banks. Full 16 × 16 tiles are stored straight to C with
`store_matrix_sync`; edge tiles go through a per-warp staging buffer so only in-bounds elements are
written.

The bench converts the same random FP32 inputs to FP16 once and gives the identical halves to the
kernel and to cuBLAS, so the check compares accumulation order only, not FP16 rounding.

| n | WMMA ms | WMMA GFLOP/s | cuBLAS FP16 GFLOP/s | % cuBLAS FP16 |
|---|---|---|---|---|
| 1024 | 0.205 | 10485.8 | 10538.5 | 99.5% |
| 2048 | 1.571 | 10936.9 | 14706.0 | 78.2% |
| 4096 | 12.965 | 10600.9 | 14146.1 | 75.0% |

At n = 4096 that is **3.25× the FP32 step 6 and 2.8× FP32 cuBLAS.** Max error against cuBLAS FP16 is
0 at n = 2048 and 4096 (both accumulate each output in the same K order through the same tensor-core
instruction) and 1 × 10⁻⁴ at 1024, where cuBLAS picks a different kernel. Correct for
n = 1, 15, 16, 17, 100, 127–130, 1001 (scalar fallback), 1024, 2048.

Nsight Compute at n = 4096:

| Metric | WMMA | cuBLAS FP16 |
|---|---|---|
| Kernel | `gemm_wmma_kernel`, 128 × 128 × 32 | `cutlass_80_tensorop_s16816gemm_f16_256x128_32x3` |
| DRAM read / write | 1.11 GB / 67 MB | 0.97 GB / 67 MB |
| Arithmetic intensity (DRAM) | 117.0 FLOP/byte | 132.0 FLOP/byte |
| Registers per thread / warps active | 94 / 33% (2 blocks per SM) | — |
| Shared load / store bank conflicts | 0 / 8.4 × 10⁶ | — |
| Tensor pipe active | 37.8% | — |
| Top stalls (per issued instruction) | math-pipe throttle 8.5, long scoreboard 8.5, barrier 2.5 | — |

### What changed

- **The arithmetic moved to tensor cores.** One `mma_sync` replaces 4096 FFMAs, so the FP32 issue
  bottleneck from step 6 is gone; the kernel runs 3.25× faster on the same structure.
- **Intensity doubled** (60 → 117 FLOP/byte) because each element is 2 bytes instead of 4. Both
  points are far right of the DRAM ridge; DRAM traffic is not the limit.

### What limits it now

- **Exposed global-load latency.** *Long scoreboard* (waiting for global loads) ties for the top
  stall: each K step loads the next tiles, waits at `__syncthreads()`, then computes. With FP16 the
  compute per tile is so short that this wait is a much bigger share of the time than in step 6.
  cuBLAS's kernel name says how it hides it: `32x3` is a 3-stage `cp.async` pipeline, so tiles for
  steps t+1 and t+2 are in flight while step t computes. That pipeline, plus its larger 256 × 128
  tile (less traffic per FLOP), is the remaining 25%.
- **Math-pipe throttle** means warps are ready but the tensor pipe is busy, so inside the compute
  phases the tensor cores are saturated. The gap is the time between those phases.
- At n = 1024 the kernel matches cuBLAS (99.5%): there are only 64 blocks, the work is short, and
  the pipelining advantage barely shows.
