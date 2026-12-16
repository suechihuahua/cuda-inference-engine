#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <cublas_v2.h>

#include "cuda_check.cuh"

int main(int argc, char** argv){
    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;   // run: ./build/matmul_cublas 2048
    const size_t bytes = (size_t)n * n * sizeof(float);

    // 1. make random A and B on the CPU
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (int i = 0; i < n * n; ++i){
        A[i] = rand() / (float)RAND_MAX;
        B[i] = rand() / (float)RAND_MAX;
    }

    // 2. GPU memory + copy over
    float *A_d, *B_d, *C_d;
    CUDA_CHECK(cudaMalloc(&A_d, bytes));
    CUDA_CHECK(cudaMalloc(&B_d, bytes));
    CUDA_CHECK(cudaMalloc(&C_d, bytes));
    CUDA_CHECK(cudaMemcpy(A_d, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B.data(), bytes, cudaMemcpyHostToDevice));

    // 3. cuBLAS handle
    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.0f, beta = 0.0f;

    // 4. warm-up (beta = 0, so C gets overwritten, no reset needed!)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                &alpha, B_d, n, A_d, n, &beta, C_d, n);   // B first!
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. timed run
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                &alpha, B_d, n, A_d, n, &beta, C_d, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops = 2.0 * n * n * n / (ms * 1e-3) / 1e9;
    std::cout << "n = " << n << ", time = " << ms << " ms, " << gflops << " GFLOP/s\n";

    // 6. copy back + spot-check a few elements on the CPU (a full check is slow at 2048)
    CUDA_CHECK(cudaMemcpy(C.data(), C_d, bytes, cudaMemcpyDeviceToHost));
    bool pass = true;
    for (int t = 0; t < 100; ++t){
        int i = rand() % n, j = rand() % n;
        float ref = 0.0f;
        for (int k = 0; k < n; ++k) ref += A[i * n + k] * B[k * n + j];
        if (std::fabs(C[i * n + j] - ref) > 1e-2f * std::fabs(ref)) pass = false;
    }
    std::cout << (pass ? "PASS" : "FAIL") << "\n";

    // 7. clean up
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
    return pass ? 0 : 1;
}