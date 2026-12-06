#include <iostream>
#include <vector>
#include <cmath>      // ceil, abs
#define CHANNELS 3   // r, g, b

// GPU: each thread converts ONE pixel
__global__ void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin,
                                           int width, int height) {
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    if(col < width && row < height){
        int grayOffset = row*width + col;
        int rgbOffset = grayOffset*CHANNELS;
        unsigned char r = Pin[rgbOffset];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 2];
        Pout[grayOffset] = 0.21f*r + 0.71f*g + 0.07f*b;
    }
}

int main() {
    int width = 76, height = 62; 
    int inBytes  = width * height * CHANNELS;
    int outBytes = width * height;         // the book's example size
    // CPU copies of the input and output images
    std::vector<unsigned char> pin(inBytes);  // input image
    std::vector<unsigned char> pout(outBytes);
    for (int i = 0; i < inBytes; i++) {
        pin[i] = i % 256;  // fill with fake pixel values
    }
    // GPU copies
    unsigned char *pin_d, *pout_d;
    cudaMalloc((void**)&pin_d, inBytes);
    cudaMalloc((void**)&pout_d, outBytes);

    cudaMemcpy(pin_d, pin.data(), inBytes, cudaMemcpyHostToDevice);

    dim3 dimBlock(16, 16, 1);
    dim3 dimGrid(ceil(width / 16.0), ceil(height / 16.0), 1);
    colorToGrayscaleConversion<<<dimGrid, dimBlock>>>(pout_d, pin_d, width, height);
    
    cudaMemcpy(pout.data(), pout_d, outBytes, cudaMemcpyDeviceToHost);
    
    bool pass = true;
    for (int i = 0; i < outBytes; i++) {
        unsigned char r = pin[i*CHANNELS];
        unsigned char g = pin[i*CHANNELS + 1];
        unsigned char b = pin[i*CHANNELS + 2];
        unsigned char expected = 0.21f*r + 0.71f*g + 0.07f*b;
        if (abs(pout[i] - expected) > 1) {
            pass = false;
            break;
        }
    }
    if (pass) {
        std::cout << "Test PASSED\n";
    } else {
        std::cout << "Test FAILED\n";
    }
    
    return 0;
}