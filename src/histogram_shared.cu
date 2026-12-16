#include <iostream>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstdlib>

#include "cuda_check.cuh"
#include "gpu_timer.cuh"
#define NUM_BINS 26

__global__ void histogramShared(const char* data, unsigned int length, unsigned int* histo){
    //initialize privatized bins
    __shared__ unsigned int s_hist[NUM_BINS];
    //block-stride loop
    for (unsigned int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x){
        //threads 0–25 each zero one bin
        s_hist[bin] = 0u;
    }
    __syncthreads();
    //histogram computation
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for(unsigned int i = tid; i < length; i += blockDim.x * gridDim.x){
        int alphabet_position = data[i] - 'a';
        if (alphabet_position >= 0 && alphabet_position < NUM_BINS){
            atomicAdd(&s_hist[alphabet_position], 1);
        }
    }
    __syncthreads();
    //privatized bins are merged to global bins
    for (unsigned int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x){
        atomicAdd(&histo[bin], s_hist[bin]);
    }

}

int main(){
    const unsigned int N = 1 << 24;
    const int numBlocks = 1024;
    std::vector<char> data(N);
    for (unsigned int i = 0; i < N; ++i){
        data[i] = 'a' + rand() % 26;
    }
    unsigned int length = data.size();
    std::vector<unsigned int> histo(26, 0);

    char* data_d;
    unsigned int* histo_d;
    CUDA_CHECK(cudaMalloc(&data_d, length * sizeof(char)));
    CUDA_CHECK(cudaMalloc(&histo_d, 26 * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemcpy(data_d, data.data(), length * sizeof(char), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(histo_d, 0, 26 * sizeof(unsigned int)));

    histogramShared<<<numBlocks, 256>>>(data_d, length, histo_d);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaMemset(histo_d, 0, 26 * sizeof(unsigned int)));

    CUDA_CHECK(cudaEventRecord(start));
     histogramShared<<<numBlocks, 256>>>(data_d, length, histo_d);
     
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    double gbps = length * sizeof(char) / (ms * 1e-3) / 1e9;
    std::cout << "time = " << ms << " ms, " << gbps << " GB/s\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaMemcpy(histo.data(), histo_d, 26 * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    std::vector<unsigned int> cpu(26, 0);
    for (char c : data) {
        int p = c - 'a';
        if (p >= 0 && p < 26) cpu[p]++;
    }

    bool pass = (histo == cpu);
    for (int i = 0; i < 26; ++i)
        std::cout << char('a' + i) << "=" << histo[i] << " ";
    std::cout << "| " << (pass ? "PASS" : "FAIL") << "\n";

    std::cout << "blocks = " << numBlocks << "\n";

    
    CUDA_CHECK(cudaFree(data_d));
    CUDA_CHECK(cudaFree(histo_d));
    return pass ? 0 : 1;
}