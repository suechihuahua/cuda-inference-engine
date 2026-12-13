# Learning log

### 2026-12-01
- **Did:** Learnt CUDA built-in variables and keywords; started vector_add.

### 2026-12-03
- **Did:** Wrote colorToGrayscale (2D grid), test PASS.
- **Learnt:** CUDA doesn't force a layout; we flatten row-major (`row * width + col`) like C. cuBLAS is column-major (week 3).

### 2026-12-06
- **Did:** Wrote naive matmul and SAXPY, both PASS.
- **Result / numbers:**
  - matmul 1024: GPU 1.167 ms, 1841 GFLOP/s, 2399× faster than CPU
  - matmul 2048: GPU 8.578 ms, 2003 GFLOP/s, 4717× faster than CPU
- **Next:** time SAXPY with GpuTimer, Ch 2 exercises.

## 2026-12-09 · Tiled matmul (PMPP ch 5)
- Built `matmul_tiled.cu` (shared-mem tiling, TILE_WIDTH 16) + reusable `gpu_timer.cuh` (20-run median)
- 1024²: naive 1841 → tiled **2862 GFLOP/s (1.55×)**, PASS
- Still memory-bound: ~672 GB/s × 4 FLOP/B ≈ 2.7 TFLOP/s ceiling
- Lesson: missing 2nd `__syncthreads()` = race; impossible GFLOP/s = kernel didn't run
- Next: bounds checks (5.5), compare vs cuBLAS, try `ncu` 

## 2026-12-10 · Sum reduction (PMPP ch 10 intro)
- Built `reduction.cu`: shared-mem tree reduction (block 256) + `atomicAdd` across blocks, PASS
- 1M: 0.025 ms (167 GB/s, 52× CPU) · 16M: 0.247 ms (**272 GB/s, 79× CPU**)
- Memory-bound (0.25 FLOP/B) → measure GB/s, ~40% of 672 GB/s peak; small N dominated by launch overhead
- Lessons: free after last use; copy size must match destination; compiler deletes unused CPU work → print result; float can't count past 2^24
- Next: histogram w/ atomics, matmul bounds checks

## Sun 13 Dec 2026: tiled matmul bounds checks
- Did: added bounds checks to the tiled matmul (PMPP 5.5): round numPhases up,
  load 0.0f for out-of-range tile elements, only write P when Row/Col < Width.
- Result: width 1000, TILE 16 → 0.717 ms, 2791 GFLOP/s, 865x vs CPU, PASS.
  Naive was ~1841 GFLOP/s at 1024, so roughly 1.5x (different sizes, not a fair comparison yet).
- Confusing: why padding with 0 keeps the sum correct; why __syncthreads()
  can't sit inside an if (every thread in the block must reach it).
- Next: tiled at 1024 (fair comparison), try TILE 32, histogram.