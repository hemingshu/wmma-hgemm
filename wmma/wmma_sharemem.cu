#include "common.h"

#define WARP_SIZE 32
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define BLOCK_THREAD_ROWS 64
#define BLOCK_THREAD_COLS 4
#define BLOCK_SIZE 256 

using namespace nvcuda;

template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS>
__global__ void wmmaSharememKernel_v0
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{
    __shared__ half s_a[BLOCK_ROWS][WMMA_K];
    __shared__ half s_b[WMMA_K][BLOCK_COLS];
    const size_t K_tiles = div_ceil(K, WMMA_K);
    const size_t row = (threadIdx.y + blockDim.y * blockIdx.y)*(BLOCK_ROWS/BLOCK_THREAD_ROWS);
    const size_t col = (threadIdx.x + blockDim.x * blockIdx.x)*(BLOCK_COLS/BLOCK_THREAD_COLS);

    if(row >= M || col >= N) return;

    //a thread read 4 half from A and 2 half from B to shared memory
    //A 64X16, B 16X32, C 64X32
    const size_t a_y = threadIdx.y;
    const size_t a_x = threadIdx.x*4; //read 4 half per thread
    const size_t b_x = (threadIdx.y *4 + threadIdx.x)%16*2; //read 2 half per thread
    const size_t b_y = (threadIdx.y *4 + threadIdx.x)/16;
    const size_t warp_id = (threadIdx.y*blockDim.x + threadIdx.x) / WARP_SIZE;
    const size_t warp_m = warp_id /2; //0,1,2,3
    const size_t warp_n = warp_id %2; //0,1
    
    //set fragment C
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
#pragma unroll
    for(size_t k = 0;k<K_tiles;k++){
       size_t gmem_a_idx = K*row + k*WMMA_K + a_x;
       size_t gmem_b_idx = (k*WMMA_K + b_y)*N + b_x + (blockDim.x * blockIdx.x)*(BLOCK_COLS/BLOCK_THREAD_COLS);
       LDST64BITS(s_a[a_y][a_x]) = LDST64BITS(A[gmem_a_idx]);
       LDST32BITS(s_b[b_y][b_x]) = LDST32BITS(B[gmem_b_idx]);
       __syncthreads();

      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
      wmma::load_matrix_sync(a_frag, &s_a[warp_m * WMMA_M][0], WMMA_K);
      wmma::load_matrix_sync(b_frag, &s_b[0][warp_n * WMMA_N], BLOCK_COLS);

     wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

     __syncthreads();
    }

   size_t c_row_base = blockIdx.y * BLOCK_ROWS + warp_m * WMMA_M;
   size_t c_col_base = blockIdx.x * BLOCK_COLS + warp_n * WMMA_N;
   size_t gmem_c_idx = c_row_base * N + c_col_base;
    //store the fragment to global memory
    wmma::store_matrix_sync(&C[gmem_c_idx], c_frag, N, wmma::mem_row_major);  
}

//combine memory to a sector of 128 bits to reduce the number of load/store instructions, but it seems no performance improvement
template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N>
__global__ void wmmaSharememKernel_v1
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   constexpr size_t SMEM_PAD = 8;  // 8 half = 16B
   constexpr size_t A_SMEM_STRIDE = WMMA_K + SMEM_PAD;   // 64 + 8 = 72 half
   constexpr size_t B_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // 128 + 8 = 136 half
   __shared__ half s_a[BLOCK_ROWS][A_SMEM_STRIDE];
   __shared__ half s_b[WMMA_K][B_SMEM_STRIDE];
   const size_t K_tiles = div_ceil(K, WMMA_K);
   //count of warps in a block
   const size_t tid = threadIdx.x;
   const size_t warp_id = tid / WARP_SIZE;
   const size_t warp_m = warp_id / 2; //0,1,2,3
   const size_t warp_n = warp_id % 2; //0,1

   const size_t a_row = tid /2; //0-128
   const size_t a_col = (tid%2)*8; //read 8 half per thread, 2 threads read one row of A
   const size_t b_row = tid /16; //0-15
   const size_t b_col = (tid%16)*8; //read 8 half per thread, 16 threads read one row of B

   const size_t gmem_a_row = blockIdx.y * BLOCK_ROWS + a_row;
   const size_t gmem_b_col = blockIdx.x * BLOCK_COLS + b_col;
   if(gmem_a_row >= M || gmem_b_col >= N) return;

   //set fragment C
   wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag[WARP_TILES_M][WARP_TILES_N];
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::fill_fragment(c_frag[i][j], 0.0f);
         }
   }

#pragma unroll
   for(size_t k = 0;k<K_tiles;k++){
      size_t gmem_a_idx = K*gmem_a_row + k*WMMA_K + a_col;
      size_t gmem_b_idx = (k*WMMA_K + b_row)*N + gmem_b_col;
      LDST128BITS(s_a[a_row][a_col]) = LDST128BITS(A[gmem_a_idx]);
      LDST128BITS(s_b[b_row][b_col]) = LDST128BITS(B[gmem_b_idx]);
      __syncthreads();

      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[i], &s_a[(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[j], &s_b[0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
         }  
      }
      __syncthreads();
   }

   size_t c_row_base = blockIdx.y * BLOCK_ROWS + warp_m * WMMA_M*WARP_TILES_M;
   size_t c_col_base = blockIdx.x * BLOCK_COLS + warp_n * WMMA_N*WARP_TILES_N;
   size_t gmem_c_idx = c_row_base * N + c_col_base;
   //store the fragment to global memory
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::store_matrix_sync(&C[gmem_c_idx + i*WMMA_M*N
            + j*WMMA_N], c_frag[i][j], N, wmma::mem_row_major);
         }
   }
}


template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N>
__global__ void wmmaSharememKernel_v2
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   // NOTE: LDST128BITS uses float4 (16B) vector load/store.
   // Shared-memory row strides must keep each row 16B-aligned. Using +1 padding
   // breaks alignment (stride*2 bytes mod 16 != 0) and causes cudaErrorMisalignedAddress.
   constexpr size_t SMEM_PAD = 8;  // 8 half = 16B
   constexpr size_t A_SMEM_STRIDE = WMMA_K * 4 + SMEM_PAD;   // 64 + 8 = 72 half
   constexpr size_t B_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // 128 + 8 = 136 half
   constexpr size_t B_SMEM_ROWS = WMMA_K * 4;                // 64 rows for 4 k-tiles

   __shared__ half smem[BLOCK_ROWS * A_SMEM_STRIDE + B_SMEM_ROWS * B_SMEM_STRIDE];
   half *s_a = smem; //128X64
   half *s_b = smem + BLOCK_ROWS * A_SMEM_STRIDE;

   const size_t K_tiles = div_ceil(K, WMMA_K);
   //count of warps in a block
   const size_t tid = threadIdx.x;
   const size_t warp_id = tid / WARP_SIZE;
   const size_t warp_m = warp_id / 2; //0,1,2,3
   const size_t warp_n = warp_id % 2; //0,1

   const size_t a_row = tid /2; //0-127
   const size_t a_col = (tid%2)*32; //read 32 half per thread, 2 threads read one row of A
   const size_t b_row = tid /4; //0-63
   const size_t b_col = (tid%4)*32; //read 32 half per thread, 4 threads read one row of B

   const size_t gmem_a_row = blockIdx.y * BLOCK_ROWS + a_row;
   const size_t gmem_b_col = blockIdx.x * BLOCK_COLS + b_col;
   if(gmem_a_row >= M || gmem_b_col >= N) return;

   //set fragment C
   wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag[WARP_TILES_M][WARP_TILES_N];
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::fill_fragment(c_frag[i][j], 0.0f);
         }
   }

#pragma unroll
   for(size_t k = 0;k<K_tiles;k+=4){
      size_t gmem_a_idx = K*gmem_a_row + k*WMMA_K + a_col;
      size_t gmem_b_idx = (k*WMMA_K + b_row)*N + gmem_b_col;
   LDST128BITS(s_a[a_row * A_SMEM_STRIDE + a_col]) = LDST128BITS(A[gmem_a_idx]);
   LDST128BITS(s_a[a_row * A_SMEM_STRIDE + a_col + WMMA_K/2]) = LDST128BITS(A[gmem_a_idx+WMMA_K/2]);
   LDST128BITS(s_a[a_row * A_SMEM_STRIDE + a_col + WMMA_K]) = LDST128BITS(A[gmem_a_idx+WMMA_K]);
   LDST128BITS(s_a[a_row * A_SMEM_STRIDE + a_col + WMMA_K*3/2]) = LDST128BITS(A[gmem_a_idx+WMMA_K*3/2]); 
      
   LDST128BITS(s_b[b_row * B_SMEM_STRIDE + b_col]) = LDST128BITS(B[gmem_b_idx]);
   LDST128BITS(s_b[b_row * B_SMEM_STRIDE + b_col + WMMA_K/2]) = LDST128BITS(B[gmem_b_idx+WMMA_K/2]);
   LDST128BITS(s_b[b_row * B_SMEM_STRIDE + b_col + WMMA_K]) = LDST128BITS(B[gmem_b_idx+WMMA_K]);
   LDST128BITS(s_b[b_row * B_SMEM_STRIDE + b_col + WMMA_K*3/2]) = LDST128BITS(B[gmem_b_idx+WMMA_K*3/2]);
      __syncthreads();

#pragma unroll    
      for(size_t kk = 0;kk<4;kk++){
         wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
         wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];

#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
            wmma::load_matrix_sync(a_frag[i], &s_a[(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M) * A_SMEM_STRIDE + kk*WMMA_K], A_SMEM_STRIDE);
         }
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::load_matrix_sync(b_frag[j], &s_b[kk * WMMA_K * B_SMEM_STRIDE + warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
         }
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
        for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }  
       }
     }
      __syncthreads();
   }

   size_t c_row_base = blockIdx.y * BLOCK_ROWS + warp_m * WMMA_M*WARP_TILES_M;
   size_t c_col_base = blockIdx.x * BLOCK_COLS + warp_n * WMMA_N*WARP_TILES_N;
   size_t gmem_c_idx = c_row_base * N + c_col_base;
   //store the fragment to global memory
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::store_matrix_sync(&C[gmem_c_idx + i*WMMA_M*N
            + j*WMMA_N], c_frag[i][j], N, wmma::mem_row_major);
         }
   }
}

void wmmaSharemem(half *A, half *B, half *C, size_t M, size_t N, size_t K)
{
   // const size_t tile_row = 4;
   // const size_t tile_col = 2;
   // const size_t block_rows = WMMA_M * tile_row;  // 64
   // const size_t block_cols = WMMA_N * tile_col;  // 32
   // dim3 block(BLOCK_THREAD_COLS, BLOCK_THREAD_ROWS);
   const size_t block_rows = 128;
   const size_t block_cols = 128;
   dim3 block(BLOCK_SIZE);
   dim3 grid(div_ceil(N, block_cols), div_ceil(M, block_rows));
   wmmaSharememKernel_v1<block_rows, block_cols, 2, 4><<<grid, block>>>(A, B, C, M, N, K);
}