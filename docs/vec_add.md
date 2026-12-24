# vec_add: measuring the bandwidth ceiling

`c[i] = a[i] + b[i]` over n = 2^26 floats (`kernels/vec_add.cu`), 256 threads per block.

It does one FLOP per 12 bytes moved (read `a`, read `b`, write `c`), so it can never be
compute-bound. That makes it a clean measurement of the memory roof for the roofline.

## Method

- Correctness: every element checked against `a[i] + b[i]` on the CPU.
- Timing: CUDA events around the kernel only, 3 warm-up launches, median of 20.
- Profile: Nsight Compute, `--set full`.

## Results (RTX 3050 Laptop)

| | Expected | Measured |
|---|---|---|
| DRAM read | 2 × 268.4 MB = 536.9 MB | 537.0 MB (ncu) |
| DRAM write | 268.4 MB | 268.4 MB (ncu) |
| Time | | 4.346 ms (events), 4.345 ms (ncu) |
| Bandwidth | 192 GB/s theoretical | **185.3 GB/s (96.5%)** |
| SM throughput | ~0 | 16% (ncu) |

Theoretical peak: 6001 MHz memory clock (12 Gbps GDDR6) × 128-bit bus = 192 GB/s.

## Takeaways

- DRAM traffic matches the hand count exactly: every byte is moved once, nothing wasted.
- At 96.5% of peak with the SMs mostly idle, the kernel is memory-bound and already at its limit.
  No code change can make it meaningfully faster.
- Arithmetic intensity is 1/12 ≈ 0.08 FLOP/byte, far left of the ridge point
  (3.9 TFLOP/s ÷ 185 GB/s ≈ 21 FLOP/byte).
- 185.3 GB/s is the measured memory roof used for every later kernel.

## Notes for later profiling

- ncu locks SM clocks to base (1.5 GHz here vs up to 2.1 GHz boost). Memory-bound vec_add is
  unaffected, but compute-bound kernels will run slower under ncu. Take times from the bench,
  byte and FLOP counts from ncu.
- Profile one launch only: `--launch-skip 3 --launch-count 1`.
