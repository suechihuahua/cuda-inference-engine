# CUDA Inference Engine

A small deep-learning inference engine written from scratch in CUDA C++: custom kernels for matmul, convolution and activations, a GPU tensor class, and benchmarks against PyTorch.

> Status: week 1 of 6, CUDA fundamentals.

## Goals
- Run a PyTorch-trained MLP (MNIST) and CNN (CIFAR-10) with my own kernels
- Match PyTorch outputs within tolerance
- Profile with Nsight Compute and optimise, with honest benchmarks

## Hardware / software
| | |
|---|---|
| GPU | RTX 5070 (12 GB) |
| OS | Windows 11 + WSL2 Ubuntu 24.04 |
| Driver | 621.40 (supports CUDA 13.5) |
| CUDA Toolkit | 13.3 |

## Build and run
```bash
cmake -B build
cmake --build build -j
./build/vector_add
./build/vector_add
./build/saxpy
./build/greyscale
./build/matmul        # or ./build/matmul 2048
```

## Progress
| Week | Kernel / feature | Status | Notes |
|---|---|---|---|
| 1 | vector add | ✅ | 621 GB/s (~90% of peak) |
| 1 | SAXPY | ✅ | |
| 1 | greyscale (2D grid) | ✅ | |
| 1 | matmul, naive | ✅ | 1841 GFLOP/s at 1024 × 1024 |
| 2 | matmul, tiled (shared memory) | ⬜ | goal: beat 1841 GFLOP/s |
| 2 | sum reduction | ⬜ | |
| 2 | histogram | ⬜ | |
| 3 | matmul vs cuBLAS | ⬜ | |
| 3 | MLP on MNIST | ⬜ | |
| 4 | CNN on CIFAR-10 | ⬜ | |
| 5 | optimisation + benchmarks | ⬜ | |

## Benchmarks
_Coming in week 5._

## What I learned
_Short notes per week go in `notes/learning-log.md`; the highlights go here at the end._
