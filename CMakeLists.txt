#copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#NVIDIA CORPORATION and its licensors retain all right, title and interest in and to this software,
#including all associated intellectual property rights. Any use, reproduction, disclosure or distribution
#of this software and related documentation without an express license agreement from NVIDIA CORPORATION is
#strictly prohibited.

cmake_minimum_required(VERSION 3.16)

project(cuda_gemm LANGUAGES CXX CUDA)

# Ensure CUDA architectures are set (CMP0104)
cmake_policy(SET CMP0104 NEW)
if (NOT CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA architectures" FORCE)
endif ()

if (POLICY CMP0146)
    cmake_policy (SET CMP0146 OLD) 
endif ()

set (CMAKE_C_FLAGS "-std=c11")
set (CMAKE_C_FLAGS_DEBUG "$ENV{CFLAGS} -O0 -g2 -ggdb")
set (CMAKE_C_FLAGS_RELEASE "$ENV{CFLAGS} -O3")

set (CMAKE_CXX_FLAGS "-std=c++11")
set (CMAKE_CXX_FLAGS_DEBUG "$ENV{CXXFLAGS} -O0 -g2 -ggdb")
set (CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O3")

set (CMAKE_EXE_LINKER_FLAGS "-Wl,--as-needed")

add_compile_options (
    -Wall
    -Werror
    -Wextra
    -Wswitch-default
    -Wfloat-equal
    -Wshadow
    -Wcast-qual
)

find_package(CUDA REQUIRED)

set (CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -std=c++11 -Xcompiler -fopenmp --expt-relaxed-constexpr")
if (${CMAKE_BUILD_TYPE} MATCHES "Debug")
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_${CMAKE_CUDA_ARCHITECTURES} -g -Xptxas=-v -O0 -G")
else ()
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_${CMAKE_CUDA_ARCHITECTURES},code=sm_${CMAKE_CUDA_ARCHITECTURES} --use_fast_math -O3")
endif ()

set (SYS_CUDART_PATH "/usr/local/cuda")
set (SYS_CUDA_DRIVER_PATH "/usr/lib/x86_64-linux-gnu")

include_directories (
    ${SYS_CUDART_PATH}/include
    ${PROJECT_SOURCE_DIR}/include
)

link_directories(
    ${SYS_CUDART_PATH}/lib64
    ${SYS_CUDA_DRIVER_PATH}
)

file(GLOB SRCS
    ${PROJECT_SOURCE_DIR}/*.cpp
    ${PROJECT_SOURCE_DIR}/*.cu
    ${PROJECT_SOURCE_DIR}/wmma/*.cu
)

cuda_add_executable(cuda_gemm ${SRCS})
target_link_libraries(cuda_gemm -lcublas)