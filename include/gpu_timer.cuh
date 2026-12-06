#pragma once
#include "cuda_check.cuh"

// Times GPU work using CUDA events. Usage:
//   GpuTimer t; t.start(); kernel<<<...>>>(...); float ms = t.stop();
struct GpuTimer {
    cudaEvent_t begin, end;
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end)); }
    ~GpuTimer() { cudaEventDestroy(begin); cudaEventDestroy(end); }
    void start() { CUDA_CHECK(cudaEventRecord(begin)); }
    float stop() {
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }
};