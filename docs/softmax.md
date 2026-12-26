# Softmax: naive to single-read

Row-wise softmax over a rows × cols FP32 matrix:
`out[r][c] = exp(x[r][c] - max_r) / Σ_c exp(x[r][c] - max_r)`. Subtracting the row max keeps
`exp` from overflowing without changing the result.

Softmax does a few operations per 8 bytes moved, far left of the 21 FLOP/byte ridge, so it is
memory-bound and the only roof that matters is DRAM bandwidth. The metric is **effective
bandwidth**: the ideal traffic (read the input once, write the output once, 2 × rows × cols × 4 B)
divided by the time, as a percentage of the 185.3 GB/s measured with [`vec_add`](vec_add.md). A
kernel that reads the input twice can therefore reach at most 2/3 of the roof.

Times from `bench/softmax_bench.cu` (median of 20, checked against a double-precision CPU
softmax, relative tolerance 1e-4), DRAM bytes from Nsight Compute.

| Step | Kernel | 4096 × 1024 | 4096 × 4096 | 4096 × 16384 | DRAM read at 4096 × 4096 |
|---|---|---|---|---|---|
| 1 | naive, one thread per row | 28.4 GB/s (15.4%) | 28.7 GB/s (15.5%) | 34.2 GB/s (18.5%) | 201 MB (3.0× input) |
| 2 | block per row, 3 passes | 160.6 GB/s (86.7%) | 93.3 GB/s (50.3%) | 91.4 GB/s (49.3%) | 187 MB (2.8×) |
| 3 | online, 2 passes | 175.3 GB/s (94.6%) | 124.0 GB/s (66.9%) | 123.1 GB/s (66.4%) | 132 MB (2.0×) |
| 4 | online + row cached in shared memory | **180.0 GB/s (97.2%)** | **182.8 GB/s (98.7%)** | **180.8 GB/s (97.6%)** | **67 MB (1.0×)** |

The input at 4096 × 4096 is 67 MB, and every kernel writes 67 MB. At 4096 × 1024 the whole input
is 16.8 MB and each row is 4 KB, so re-reads mostly hit cache and every coalesced kernel looks good;
the larger shapes show the real cost of each extra pass.

## 1. Naive (`kernels/softmax/01_naive.cuh`)

One thread per row, three loops over the row: find the max, sum `exp(x - max)`, write
`exp(x - max) / sum`.

- **Uncoalesced.** The 32 threads of a warp walk 32 different rows, so every warp load touches 32
  separate 32-byte sectors, the same pattern as GEMM step 1.
- **Too little parallelism.** 4096 rows is 4096 threads, 128 warps for 16 SMs.
- **Three reads of the input** (201 MB at 4096 × 4096): the rows are far too large for each thread's
  share of the cache.

15–18% of the bandwidth roof.

## 2. Block per row (`kernels/softmax/02_block.cuh`)

One 256-thread block per row, same three passes, but now neighbouring threads read neighbouring
elements, so every load is coalesced. The max and the sum are combined across the block with a
shared-memory tree reduction (`block_reduce`): 256 partials → 128 → … → 1, a `__syncthreads()` per
round.

At 4096 × 1024 this is 86.7% of the roof: a 4 KB row is still in L1/L2 for passes 2 and 3. At 4096
cols and up, each row is 16 KB or more, the rows in flight across 16 SMs no longer fit in the 2 MB
L2, and **passes 2 and 3 go back to DRAM**: 187 MB read for a 67 MB input. Three reads plus one write
against an ideal of one plus one caps it at 2/4 = 50%, and it measures 49–50%.

## 3. Online softmax (`kernels/softmax/03_online.cuh`)

Compute the max and the sum in **one** read by keeping a running pair `(m, s)` where `s` is the sum
of `exp(x - m)` so far. For each new `x`:

- `x ≤ m`: `s += exp(x - m)`
- `x > m`: the old sum was relative to the old max, so rescale it: `s = s · exp(m - x) + 1`, `m = x`

Two partial pairs combine the same way: `m = max(m₁, m₂)`, `s = s₁·exp(m₁ - m) + s₂·exp(m₂ - m)`.
That is associative, so each thread can process its strided slice, then the pairs are merged in any
order. (This rescaling trick is the core of FlashAttention.)

- **Warp shuffles instead of a shared-memory tree.** `__shfl_xor_sync` exchanges registers directly
  between lanes; five rounds combine a warp with no shared memory or barriers. One thread then
  merges the 8 per-warp pairs (`block_maxsum`).
- **`float4` loads and stores** when `cols % 4 == 0` (rows stay 16-byte aligned), scalar otherwise.
- **Empty partials.** A thread with no elements holds `(-inf, 0)`; combining two of those would
  compute `-inf - (-inf) = NaN`, so `ms_combine` skips an empty side.

Pass 2 (normalize and write) still reads the row again, and at 16 KB+ rows that second read still
comes from DRAM: 132 MB for a 67 MB input. Two reads plus one write caps it at 2/3 = 66.7%; it
measures 66–67%. One pass removed, exactly the predicted gain.

## 4. Row cached in shared memory (`kernels/softmax/04_cached.cuh`)

Same online pass, but as each thread reads its `float4`s it also writes them to a dynamic
shared-memory buffer holding the whole row. The `__syncthreads()` inside `block_maxsum` publishes
that buffer, and pass 2 reads the row from shared memory instead of DRAM. **The input is read from
DRAM exactly once** (67.1 MB read for 67.1 MB of input, 268.5 MB for 268.4 MB at 16384 cols).

- **Shared-memory size sets the limit.** A row of `cols` floats needs `4 · cols` bytes; sm_86 allows
  up to 99 KB per block once the kernel opts in with `cudaFuncSetAttribute`. Rows up to 96 KB
  (24576 floats) use this kernel; longer rows fall back to step 3.
- **Block size follows the row.** A 64 KB row leaves room for only one block per SM, so rows of 8192
  floats or more get 1024 threads (32 warps) to keep enough loads in flight; shorter rows keep 256
  threads and several blocks per SM.

97–99% of the 185.3 GB/s measured roof on all three shapes, 1.47× step 3 at 4096 × 4096. Correct for
1×1, 1×5, 3×7, 5×31, 7×257, 9×1023, 33×1024, 100×4096, 3×8191, 2×24576, and the fallback at
2×24577 and 1×30000.

### What limits it now

Nothing worth chasing: it moves the minimum bytes at ~98% of what `vec_add` achieves, and `vec_add`
is the practical DRAM ceiling. The next real gain is fusion: computing softmax inside a larger
kernel (as attention does) so the scores never round-trip through DRAM at all.
