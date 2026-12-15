#include <iostream>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstdlib>

#include "cuda_check.cuh"

__global__ void histogramKernel(const char* data, unsigned int length, unsigned int* histo){
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length){
        int alphabet_position = data[i] - 'a';
        if (alphabet_position >= 0 && alphabet_position < 26){
            atomicAdd(&histo[alphabet_position], 1);
        }
    }
}

int main(){
    const unsigned int N = 1 << 24;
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

    histogramKernel<<<(length + 255) / 256, 256>>>(data_d, length, histo_d);
    CUDA_CHECK(cudaGetLastError());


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

    
    CUDA_CHECK(cudaFree(data_d));
    CUDA_CHECK(cudaFree(histo_d));
    return pass ? 0 : 1;
}