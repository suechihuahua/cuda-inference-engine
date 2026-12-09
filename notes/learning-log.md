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