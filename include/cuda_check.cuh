#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA API call: CUDA_CHECK(cudaMalloc(&ptr, bytes));
// Prints the failing call, file and line, then exits.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  %s\n", #call, \
                         __FILE__, __LINE__, cudaGetErrorString(err_));       \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Call right after a kernel launch: launches don't return an error code.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
