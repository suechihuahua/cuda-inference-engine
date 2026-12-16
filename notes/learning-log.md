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

## 2026-12-15 — Histogram (PMPP ch 9)
**Did:** made matmul_tiled + reduction return pass ? 0 : 1. Built histogram_atomics
(26 letter bins, 16M random chars) and histogram_shared (privatized s_hist +
grid-stride loop). Both PASS vs CPU.
**Learned:**
- hist[x]++ = read/add/write → threads overwrite each other (race). atomicAdd fixes it;
  only threads hitting the SAME bin wait.
- Global = VRAM (off-chip, slow), shared = inside each SM (fast, per block),
  registers = per thread. A plain local var is private, not global.
- Shared mem starts as garbage and the CPU can't memset it → threads zero it
  (block-stride loop), then __syncthreads().
- Rule: zero shared mem only if the first touch is += / atomicAdd, not =.
- __syncthreads() between "write shared" and "read shared"; never inside a
  divergent if.
**Confused me:** visualising block-stride loops (card-dealing analogy helped),
why atomics are still "parallel".
**Next:** time both histograms with timeGPU, then matmul vs cuBLAS.

## 2026-12-16: Timing histograms + cuBLAS baseline

**Histogram timing** (N = 2^24 chars, 256 threads/block, kernel-only, all PASS)
| Version | Blocks | ms | GB/s |
|---|---|---|---|
| atomics (global) | 65536 | 2.339 | 7.2 |
| shared + grid-stride | 48 | 0.232 | 72 |
| shared + grid-stride | 192 | 0.062 | ~270 |
| shared + grid-stride | 1024 | 0.089 | 188 (noisy) |
| shared + grid-stride | **4096** | **0.050** | **333** |
| shared + grid-stride | 262144 | 0.551 | 30 |

**Matmul vs cuBLAS** (GFLOP/s, all PASS)
| n | Naive | Tiled | cuBLAS |
|---|---|---|---|
| 1024 | 1841 | 2776 | 17431 |
| 2048 | 2003 | (todo) | 22912 |

**Learnt**
- cudaEvent_t is a handle. The GPU timestamps flags in its queue; launches are async, so sync before reading.
- Warm up before timing. Reset accumulating outputs (histogram) before the timed run; Sgemm with beta = 0 overwrites, so no reset needed.
- <<<blocks, threads>>>: 256 threads by default. Without a stride loop, blocks = (N + 255) / 256; with a grid-stride loop, tune for speed.
- Privatization gives ~47x. Block count has a sweet spot (coarsening, PMPP 9.6).
- cuBLAS is column-major. Pass B first so Bᵀ·Aᵀ = (AB)ᵀ reads back as AB in row-major.
- Link with CUDA::cublas (find_package after project()). cuBLAS returns cublasStatus_t, so it needs its own CHECK macro.
- My tiled kernel is ~16% of cuBLAS. The gap: register tiling, float4 loads, tensor cores.

**Next:** tiled at 2048; tensor + Linear + ReLU; stretch goal of register tiling.