// Week 1: naive matrix multiply (PMPP 3.4). One thread per output element.
// Build: see README. Run: ./build/matmul [width]   (default 1024)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_check.cuh"

// GPU: each thread computes ONE element of P = M x N (square, width x width)
__global__ void MatrixMulKernel(const float* M, const float* N, float* P, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width && col < width) {
        float Pvalue = 0.0f;
        for (int k = 0; k < width; k++) {
            Pvalue += M[row * width + k] * N[k * width + col];
        }
        P[row * width + col] = Pvalue;
    }
}

// CPU reference: same maths, loops instead of threads
void matmulCPU(const float* M, const float* N, float* P, int width) {
    for (int row = 0; row < width; row++) {
        for (int col = 0; col < width; col++) {
            float sum = 0.0f;
            for (int k = 0; k < width; k++) {
                sum += M[row * width + k] * N[k * width + col];
            }
            P[row * width + col] = sum;
        }
    }
}

int main(int argc, char** argv) {
    const int width = (argc > 1) ? std::atoi(argv[1]) : 1024;
    const int size = width * width;
    const size_t bytes = static_cast<size_t>(size) * sizeof(float);

    std::vector<float> M(size), N(size), P(size), expected(size);
    for (int i = 0; i < size; i++) {
        M[i] = (i % 10) * 0.1f;
        N[i] = (i % 7) * 0.1f;
    }

    float *M_d = nullptr, *N_d = nullptr, *P_d = nullptr;
    CUDA_CHECK(cudaMalloc(&M_d, bytes));
    CUDA_CHECK(cudaMalloc(&N_d, bytes));
    CUDA_CHECK(cudaMalloc(&P_d, bytes));
    CUDA_CHECK(cudaMemcpy(M_d, M.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_d, N.data(), bytes, cudaMemcpyHostToDevice));

    dim3 dimBlock(16, 16);
    dim3 dimGrid((width + 15) / 16, (width + 15) / 16);

    // Warm-up launch (the first launch includes one-off setup cost)
    MatrixMulKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed launch
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    MatrixMulKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(P.data(), P_d, bytes, cudaMemcpyDeviceToHost));

    // CPU reference, timed
    auto t0 = std::chrono::steady_clock::now();
    matmulCPU(M.data(), N.data(), expected.data(), width);
    auto t1 = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Compare (relative tolerance: each answer is a sum of `width` products)
    bool pass = true;
    for (int i = 0; i < size; i++) {
        float diff = std::fabs(P[i] - expected[i]);
        if (diff > 1e-3f * std::fabs(expected[i]) + 1e-3f) {
            std::printf("Mismatch at %d: GPU %f, CPU %f\n", i, P[i], expected[i]);
            pass = false;
            break;
        }
    }

    // 2 x width^3 floating-point operations (one multiply + one add per step)
    double gflops = 2.0 * width * width * width / (gpu_ms * 1e6);
    std::printf("width %d | GPU %.3f ms (%.0f GFLOP/s) | CPU %.0f ms | %.0fx faster | %s\n",
                width, gpu_ms, gflops, cpu_ms, cpu_ms / gpu_ms, pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(M_d));
    CUDA_CHECK(cudaFree(N_d));
    CUDA_CHECK(cudaFree(P_d));
    return pass ? 0 : 1;
}