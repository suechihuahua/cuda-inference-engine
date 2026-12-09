// Week 1, day 2: first kernel.
// Build: see README. Run: ./build/vector_add [n]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_check.cuh"
#include "gpu_timer.cuh"

// GPU: each thread adds one element.
__global__ 
void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];  // guard: last block may have extra threads
}

// CPU reference: the "correct answer" we test the GPU against.
void vector_add_cpu(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 24);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    // Host data
    std::vector<float> h_a(n), h_b(n), h_c(n), h_ref(n);
    for (int i = 0; i < n; ++i) {
        h_a[i] = std::sin(static_cast<float>(i));
        h_b[i] = std::cos(static_cast<float>(i));
    }

    // Device data
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;  // round up

    // Warm-up launch (first launch includes one-off setup cost)
    vector_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed launch
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    vector_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // Check against CPU
    vector_add_cpu(h_a.data(), h_b.data(), h_ref.data(), n);
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(h_c[i] - h_ref[i]));
    const bool pass = max_err < 1e-5f;

    // 3 arrays moved (read a, read b, write c)
    const double gbps = 3.0 * bytes / (ms * 1e6);
    std::printf("n = %d | kernel %.3f ms | %.1f GB/s | max error %g | %s\n", n, ms, gbps,
                max_err, pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return pass ? 0 : 1;
}
