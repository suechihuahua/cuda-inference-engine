#include <iostream>
#include <cmath>
#include <cstdio>
#include <vector>

#include "cuda_check.cuh"
#include "gpu_timer.cuh"
// Idea s = [1,2,3,4,5, ..]
// thread 0 does s[0] += s[blockDim.x/2], thread 1 does s[1] += s[blockDim.x/2 + 1], etc.


__global__ void reduceKernel(const float* M, int width, float* result) {
    __shared__ float s[256];   // one slot per thread in the block
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    if (id < width) {
        s[tid] = M[id];
    }
    else{
        s[tid] = 0.0f;
    }
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(result, s[0]);
}

void reduce(const float* N, int width, float* result_CPU){
    float sum {};
    for (int i = 0; i < width; ++i){
        sum += N[i];
    }
    *result_CPU = sum;
}

int main(){
    int N = 1 << 24; 
    int size = N * sizeof(float);
    float p {};
    float result_CPU {};
    
    std::vector<float> M(N);
    for (int i = 0; i < N; ++i){
        M[i] = 1.0f; // Initialize with 1.0 for simplicity
    }
    reduce(M.data(), N, &result_CPU);
    float *M_d, *P_d;
    CUDA_CHECK(cudaMalloc(&M_d, size));    
    CUDA_CHECK(cudaMalloc(&P_d, sizeof(float)));
    CUDA_CHECK(cudaMemset(P_d, 0, sizeof(float))); 
    CUDA_CHECK(cudaMemcpy(M_d, M.data(), size, cudaMemcpyHostToDevice));

    dim3 dimBlock(256);
    dim3 dimGrid(ceil(N / (float)dimBlock.x));
    reduceKernel<<<dimGrid, dimBlock>>>(M_d, N, P_d);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(&p, P_d, sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "Sum: " << p << " (expected " << N << ")\n";

    if (std::fabs(result_CPU - p) < 1e-3 * result_CPU) {   // within 0.1%
        std::cout << "Success: GPU and CPU results match!\n";
    } else {
        std::cout << "Error: GPU and CPU results do not match!\n";
    }
    
    TimeStats t = timeGPU([&] {
        cudaMemset(P_d, 0, sizeof(float));                 // reset every run, or the sums pile up!
        reduceKernel<<<dimGrid, dimBlock>>>(M_d, N, P_d);
    });
    double cpu_ms = timeCPU([&] { reduce(M.data(), N, &result_CPU); });
    std::cout << "CPU sum: " << result_CPU << "\n";

    double gbps = (double)size / (t.median_ms * 1e6);      // bytes read / time
    printf("reduce N=%d | GPU median %.3f ms (%.0f GB/s) | CPU %.3f ms | %.1fx faster\n",
        N, t.median_ms, gbps, cpu_ms, cpu_ms / t.median_ms);
        
    
    CUDA_CHECK(cudaFree(M_d));
    CUDA_CHECK(cudaFree(P_d));
    return 0;
}