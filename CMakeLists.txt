cmake_minimum_required(VERSION 3.24)
 

# Compile for the GPU in this machine (RTX 5070 = sm_120).
# Override if needed: cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(cuda_inference_engine LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -lineinfo lets Nsight Compute map hot spots back to your source lines.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# One executable per kernel for now. Add new ones here.
add_executable(vector_add src/vector_add.cu)
target_include_directories(vector_add PRIVATE include)
add_executable(greyscale src/greyscale.cu)
target_include_directories(greyscale PRIVATE include)
add_executable(matmul src/matmul.cu)
target_include_directories(matmul PRIVATE include)
add_executable(saxpy src/saxpy.cu)
target_include_directories(saxpy PRIVATE include)
add_executable(matmul_tiled src/matmul_tiled.cu)
target_include_directories(matmul_tiled PRIVATE include)
add_executable(reduction src/reduction.cu)
target_include_directories(reduction PRIVATE include)
add_executable(histogram_atomics src/histogram_atomics.cu)
target_include_directories(histogram_atomics PRIVATE include)
add_executable(histogram_shared src/histogram_shared.cu)
target_include_directories(histogram_shared PRIVATE include)
add_executable(matmul_cublas src/matmul_cublas.cu)
target_include_directories(matmul_cublas PRIVATE include)
target_link_libraries(matmul_cublas PRIVATE CUDA::cublas) 