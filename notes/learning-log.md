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
