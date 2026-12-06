// Week 1: colour to greyscale (PMPP ch 3).
// Build: see README. Run: ./build/greyscale
#include <cmath>       // ceil
#include <cstdlib>     // abs
#include <iostream>
#include <vector>

#include "cuda_check.cuh"

#define CHANNELS 3     // r, g, b

// GPU: each thread converts ONE pixel
__global__ void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin,
                                           int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {             // skip threads outside the image
        int grayOffset = row * width + col;        // position in Pout (1 byte per pixel)
        int rgbOffset  = grayOffset * CHANNELS;    // position in Pin (3 bytes per pixel)
        unsigned char r = Pin[rgbOffset];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 2];
        Pout[grayOffset] = 0.21f * r + 0.71f * g + 0.07f * b;
    }
}

int main() {
    int width = 76, height = 62;                   // the book's example size
    int inBytes  = width * height * CHANNELS;
    int outBytes = width * height;

    // CPU copies
    std::vector<unsigned char> pin(inBytes);
    std::vector<unsigned char> pout(outBytes);
    for (int i = 0; i < inBytes; i++) {
        pin[i] = i % 256;                          // fake pixel values
    }

    // GPU copies
    unsigned char *pin_d = nullptr, *pout_d = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&pin_d, inBytes));
    CUDA_CHECK(cudaMalloc((void**)&pout_d, outBytes));
    CUDA_CHECK(cudaMemcpy(pin_d, pin.data(), inBytes, cudaMemcpyHostToDevice));

    // 2D launch: 16 x 16 threads per block, enough blocks to cover the image
    dim3 dimBlock(16, 16, 1);
    dim3 dimGrid(ceil(width / 16.0), ceil(height / 16.0), 1);
    colorToGrayscaleConversion<<<dimGrid, dimBlock>>>(pout_d, pin_d, width, height);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cudaMemcpy(pout.data(), pout_d, outBytes, cudaMemcpyDeviceToHost));

    // Check against the CPU (allow a difference of 1 for rounding)
    bool pass = true;
    for (int i = 0; i < outBytes; i++) {
        unsigned char r = pin[i * CHANNELS];
        unsigned char g = pin[i * CHANNELS + 1];
        unsigned char b = pin[i * CHANNELS + 2];
        unsigned char expected = 0.21f * r + 0.71f * g + 0.07f * b;
        if (abs(pout[i] - expected) > 1) {
            std::cout << "Mismatch at pixel " << i << ": GPU " << (int)pout[i]
                      << ", CPU " << (int)expected << "\n";
            pass = false;
            break;
        }
    }
    std::cout << width << " x " << height << " image | "
              << (pass ? "PASS" : "FAIL") << "\n";

    CUDA_CHECK(cudaFree(pin_d));
    CUDA_CHECK(cudaFree(pout_d));
    return pass ? 0 : 1;
}