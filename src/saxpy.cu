#include <iostream>
#include <vector>
#include <cmath>

#include "cuda_check.cuh"
// SAXPY: each thread computes ONE element of Y = a * X + Y
__global__
void saxpykernel(float a, const float* x, float* y, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n){
        y[i] = a * x[i] + y[i];
    }
}

void saxpy_cpu(float a, const float* x, const float* y_in, float* y_out, int n){
        for (int i = 0; i < n; i++){
            y_out[i] = a * x[i] + y_in[i];
        }
    }

int main(){
    const int n = 1 << 20;                     // about 1 million elements
    const float a = 2.0f;
    const size_t bytes = n * sizeof(float);
    
    std::vector<float> x(n), y(n), result(n), ref(n);
    for(int i = 0 ; i < n; i++){
        x[i] = (i % 100) * 0.1f;
        y[i] = (i % 50) * 0.2f;
    }
    
    // GPU memory
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));

    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    saxpykernel<<<blocks, threads>>>(a, d_x, d_y, n);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cudaMemcpy(result.data(), d_y, bytes, cudaMemcpyDeviceToHost));

    //CPU reference
    saxpy_cpu(a, x.data(), y.data(), ref.data(), n);
    bool pass = true;
    for (int i = 0; i < n; i++) {
        if (std::fabs(result[i] - ref[i]) > 1e-5f * std::fabs(ref[i]) + 1e-5f) {
            std::cout << "Mismatch at " << i << ": GPU " << result[i]
                      << ", CPU " << ref[i] << "\n";
            pass = false;
            break;
        }
    }
    std::cout << "SAXPY n = " << n << " | " << (pass ? "PASS" : "FAIL") << "\n";

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return pass ? 0 : 1;
}