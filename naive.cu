#include "common.h"

__global__ void naive_gemm_kernel(
    const half *__restrict__ A,
     const half* __restrict__ B, 
     half* __restrict__ C, 
     size_t M, size_t N, size_t K) 
{
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row >= M || col >= N) return;

    half sum  = 0.0;
#pragma unroll
    for(size_t i=0; i<K; i++) {
        sum += A[row * K + i] * B[i * N + col];
    }

    C[row * N + col] = sum;
}

void naive_gemm(
    half* A, 
    half* B, 
    half* C, 
    size_t M, size_t N, size_t K) 
{
    dim3 block(16, 16);
    dim3 grid(div_ceil(N, block.x), div_ceil(M, block.y));
    naive_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
}