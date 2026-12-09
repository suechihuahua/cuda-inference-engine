// include/gpu_timer.cuh
#pragma once
#include <algorithm>
#include <chrono>
#include <vector>
#include "cuda_check.cuh"

struct TimeStats { float median_ms; float min_ms; };

// Time GPU work: warm-ups, then `iters` timed runs. Returns median + min (ms).
template <typename F>
TimeStats timeGPU(F work, int iters = 20, int warmup = 3) {
    for (int i = 0; i < warmup; ++i) work();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        work();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(times.begin(), times.end()); 
    return { times[iters / 2], times[0] };
}

// Time CPU work once (CPU matmul is slow, no need to repeat)
template <typename F>
double timeCPU(F work) {
    auto t0 = std::chrono::steady_clock::now();
    work();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline double gflops(double flops, float ms) { return flops / (ms * 1e6); }