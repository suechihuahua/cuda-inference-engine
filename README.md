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
| Driver | _fill in_ |
| CUDA Toolkit | _fill in (`nvcc --version`)_ |

## Build and run
```bash
cmake -B build
cmake --build build -j
./build/vector_add
```

## Progress
| Week | Kernel / feature | Status | Notes |
|---|---|---|---|
| 1 | vector add | ⬜ | |
| 1 | SAXPY | ⬜ | |
| 1 | sum reduction | ⬜ | |
| 1 | histogram | ⬜ | |
| 2 | GPU sort vs CPU hybrid sort | ⬜ | |
| 2 | matmul naive / tiled | ⬜ | |
| 3 | matmul vs cuBLAS | ⬜ | |
| 3 | MLP on MNIST | ⬜ | |
| 4 | CNN on CIFAR-10 | ⬜ | |
| 5 | optimisation + benchmarks | ⬜ | |

## Benchmarks
_Coming in week 5._

## What I learned
_Short notes per week go in `notes/learning-log.md`; the highlights go here at the end._
