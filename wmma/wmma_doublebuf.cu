#include "common.h"

#define WARP_SIZE 32
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define BLOCK_SIZE 256
using namespace nvcuda;

template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N>
__global__ void wmmaDoublebufKernel
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   __shared__ half s_a[2][BLOCK_ROWS][WMMA_K];
   __shared__ half s_b[2][WMMA_K][BLOCK_COLS];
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

   //k = 0;
   {
        size_t gmem_a_idx = K*gmem_a_row +a_col;
        size_t gmem_b_idx = b_row*N + gmem_b_col;
        uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[0][a_row][a_col]);
        uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[0][b_row][b_col]);
        CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
        CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
        CP_ASYNC_COMMIT_GROUP();
         
   }

#pragma unroll
   for(size_t k = 1;k<K_tiles;k++){
      int smem_idx = k%2;
      int smem_idx_pre = (k-1)%2;
      
      size_t gmem_a_idx = K*gmem_a_row + k*WMMA_K + a_col;
      size_t gmem_b_idx = (k*WMMA_K + b_row)*N + gmem_b_col;
      uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[smem_idx][a_row][a_col]);
      uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[smem_idx][b_row][b_col]);
      CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      CP_ASYNC_COMMIT_GROUP();
      
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();

      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], WMMA_K);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], BLOCK_COLS);
      }
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
         }  
      }
   }

   //last k tile
   {
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();
      int smem_idx_pre = (K_tiles-1)%2;
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
            wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], WMMA_K);
        }
#pragma unroll
        for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], BLOCK_COLS);
        }
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
            for(size_t j = 0;j<WARP_TILES_N;j++){
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j
], c_frag[i][j]);
            }
        }   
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

//combine memory to a sector of 128 bits to reduce the number of load/store instructions, but it seems no performance improvement
template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N>
__global__ void wmmaStageKernel_v1
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   constexpr size_t SMEM_PAD = 8;  // 8 half = 16B
   constexpr size_t A_SMEM_STRIDE = WMMA_K + SMEM_PAD;   // 64 + 8 = 72 half
   constexpr size_t B_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // 128 + 8 = 136 half
   constexpr size_t C_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;
   //__shared__ half smem[2*(BLOCK_ROWS*A_SMEM_STRIDE + WMMA_K*B_SMEM_STRIDE)];
   __shared__ half smem[C_SMEM_STRIDE*BLOCK_ROWS];
   half* s_a = smem;
   half* s_b = smem + 2*BLOCK_ROWS*A_SMEM_STRIDE;
//    __shared__ half s_a[2][BLOCK_ROWS][A_SMEM_STRIDE];
//    __shared__ half s_b[2][WMMA_K][B_SMEM_STRIDE];
   const size_t K_tiles = div_ceil(K, WMMA_K);
   //count of warps in a block
   const size_t tid = threadIdx.x;
   const size_t warp_id = tid / WARP_SIZE;
   //const size_t lane_id = threadIdx.x % WARP_SIZE;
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

   //k=0
   {
     size_t gmem_a_idx = K*gmem_a_row +a_col;
     size_t gmem_b_idx = b_row*N + gmem_b_col;
     uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[0*BLOCK_ROWS*A_SMEM_STRIDE + a_row*A_SMEM_STRIDE + a_col]);
     uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[0*BLOCK_ROWS*B_SMEM_STRIDE + b_row*B_SMEM_STRIDE + b_col]);
     CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
     CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));  
     CP_ASYNC_COMMIT_GROUP();
     CP_ASYNC_WAIT_GROUP(0);  
     __syncthreads();
   }

#pragma unroll
   for(size_t k = 1;k<K_tiles;k++){
      int smem_idx = k%2;
      int smem_idx_pre = (k-1)%2;
      
      size_t gmem_a_idx = K*gmem_a_row + k*WMMA_K + a_col;
      size_t gmem_b_idx = (k*WMMA_K + b_row)*N + gmem_b_col;
      uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[smem_idx*BLOCK_ROWS*A_SMEM_STRIDE + a_row*A_SMEM_STRIDE + a_col]);
      uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[smem_idx*WMMA_K*B_SMEM_STRIDE + b_row*B_SMEM_STRIDE + b_col]);
      CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      CP_ASYNC_COMMIT_GROUP();

      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre*BLOCK_ROWS*A_SMEM_STRIDE + (warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)*A_SMEM_STRIDE + 0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre*WMMA_K*B_SMEM_STRIDE + 0*B_SMEM_STRIDE + warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
         }  
      }
 
      CP_ASYNC_WAIT_GROUP(0);
      __syncthreads();
   }

      //last k tile
   {
      int smem_idx_pre = (K_tiles-1)%2;
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
            wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre*BLOCK_ROWS*A_SMEM_STRIDE + (warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)*A_SMEM_STRIDE + 0], A_SMEM_STRIDE);
        }
#pragma unroll
        for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre*WMMA_K*B_SMEM_STRIDE + 0*B_SMEM_STRIDE + warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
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
    
   size_t smem_c_idx = warp_m * WMMA_M*WARP_TILES_M*C_SMEM_STRIDE + warp_n * WMMA_N*WARP_TILES_N;
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::store_matrix_sync(&smem[smem_c_idx + i*WMMA_M*C_SMEM_STRIDE + j*WMMA_N], c_frag[i][j], C_SMEM_STRIDE, wmma::mem_row_major);
         }
    }
    __syncthreads();

   const size_t tidx =tid / BLOCK_ROWS; //0,1
   const size_t tidy = tid % BLOCK_ROWS; //0-127
   smem_c_idx =  tidy*C_SMEM_STRIDE + tidx*BLOCK_COLS/2;
   size_t gmem_c_idx = (blockIdx.y * BLOCK_ROWS + tidy)*N + blockIdx.x * BLOCK_COLS + tidx*BLOCK_COLS/2;
#pragma unroll
   for(int i = 0;i<8;i++)
   {
     LDST128BITS(C[gmem_c_idx + i*8]) = LDST128BITS(smem[smem_c_idx + i*8]);
   }
}

//combine memory to a sector of 128 bits to reduce the number of load/store instructions, but it seems no performance improvement
template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N>
__global__ void wmmaDoublebufKernel_v1
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   constexpr size_t SMEM_PAD = 8;  // 8 half = 16B
   constexpr size_t A_SMEM_STRIDE = WMMA_K + SMEM_PAD;   // 64 + 8 = 72 half
   constexpr size_t B_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // 128 + 8 = 136 half
   __shared__ half s_a[2][BLOCK_ROWS][A_SMEM_STRIDE];
   __shared__ half s_b[2][WMMA_K][B_SMEM_STRIDE];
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

   //k=0
   {
     size_t gmem_a_idx = K*gmem_a_row +a_col;
     size_t gmem_b_idx = b_row*N + gmem_b_col;
     uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[0][a_row][a_col]);
     uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[0][b_row][b_col]);
     CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
     CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));  
     CP_ASYNC_COMMIT_GROUP();
   }

#pragma unroll
   for(size_t k = 1;k<K_tiles;k++){
      int smem_idx = k%2;
      int smem_idx_pre = (k-1)%2;
      
      size_t gmem_a_idx = K*gmem_a_row + k*WMMA_K + a_col;
      size_t gmem_b_idx = (k*WMMA_K + b_row)*N + gmem_b_col;
      uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[smem_idx][a_row][a_col]);
      uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[smem_idx][b_row][b_col]);
      CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      CP_ASYNC_COMMIT_GROUP();

      CP_ASYNC_WAIT_GROUP(1);  
      __syncthreads();

      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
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

   //last k tile
   {
      CP_ASYNC_WAIT_GROUP(0);  
      __syncthreads();
      int smem_idx_pre = (K_tiles-1)%2;
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_TILES_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_TILES_N];
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
            wmma::load_matrix_sync(a_frag[i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
        }
#pragma unroll
        for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::load_matrix_sync(b_frag[j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
        }
#pragma unroll
        for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
            for(size_t j = 0;j<WARP_TILES_N;j++){
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }   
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

void wmmaDoublebuf(half *A, half *B, half *C, size_t M, size_t N, size_t K)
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
   wmmaDoublebufKernel_v1<block_rows, block_cols, 2, 4><<<grid, block>>>(A, B, C, M, N, K);
}