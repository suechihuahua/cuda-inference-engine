#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>                 

#include "cuda_check.cuh"
#include "gpu_timer.cuh"          

#define TILE_WIDTH 16

__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];
    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;
    float Pvalue = 0;
    int numPhases = (Width + TILE_WIDTH - 1) / TILE_WIDTH;   
    for (int ph = 0; ph < numPhases; ++ph) {
        int mCol = ph * TILE_WIDTH + tx;
        int nRow = ph * TILE_WIDTH + ty;
        Mds[ty][tx] = (Row < Width && mCol < Width) ? M[Row * Width + mCol] : 0.0f;
        Nds[ty][tx] = (nRow < Width && Col < Width) ? N[nRow * Width + Col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE_WIDTH; ++k)
            Pvalue += Mds[ty][k] * Nds[k][tx];
        __syncthreads();
    }
    if (Row < Width && Col < Width)                          
        P[Row * Width + Col] = Pvalue;
}

int main() {
    int width = 1000;            
    int size = width * width;
    std::vector<float> M(size), N(size), P(size);
    for (int i = 0; i < size; i++) {
        M[i] = (i % 10) * 0.1f;
        N[i] = (i % 7) * 0.1f;
    }

    float *M_d, *N_d, *P_d;
    CUDA_CHECK(cudaMalloc((void**)&M_d, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&N_d, size * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&P_d, size * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(M_d, M.data(), size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_d, N.data(), size * sizeof(float), cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    int blocks = (width + TILE_WIDTH - 1) / TILE_WIDTH;
    dim3 dimGrid(blocks, blocks);

    TimeStats t = timeGPU([&] {
        matrixMulKernel<<<dimGrid, threadsPerBlock>>>(M_d, N_d, P_d, width);
    });

    CUDA_CHECK(cudaMemcpy(P.data(), P_d, size * sizeof(float), cudaMemcpyDeviceToHost));

   
    std::vector<float> expected(size);
    double cpu_ms = timeCPU([&] {
        for (int row = 0; row < width; row++)
            for (int col = 0; col < width; col++) {
                float sum = 0;
                for (int k = 0; k < width; k++)
                    sum += M[row * width + k] * N[k * width + col];
                expected[row * width + col] = sum;
            }
    });

    bool pass = true;
    for (int i = 0; i < size; i++) {
        float diff = fabs(P[i] - expected[i]);
        if (diff > 1e-3f * fabs(expected[i]) + 1e-3f) {
            std::cout << "Mismatch at " << i << ": GPU " << P[i]
                      << ", CPU " << expected[i] << std::endl;
            pass = false;
            break;
        }
    }

    
    double flops = 2.0 * width * width * width;
    printf("tiled width %d | GPU median %.3f ms, min %.3f ms (%.0f GFLOP/s) | CPU %.0f ms | %.0fx faster | %s\n",
           width, t.median_ms, t.min_ms, gflops(flops, t.median_ms),
           cpu_ms, cpu_ms / t.median_ms, pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(M_d));
    CUDA_CHECK(cudaFree(N_d));
    CUDA_CHECK(cudaFree(P_d));
    return pass ? 0 : 1;  
}