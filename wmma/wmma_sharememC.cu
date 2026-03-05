#include "common.h"

#define WARP_SIZE 32
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define WMMA_TILE_K 32
#define WARP_PER_A_ROW 64
#define WARP_PER_B_ROW 16
#define BLOCK_SIZE 256
#define BLOCK_STRIDE 16
using namespace nvcuda;

template<const size_t BLOCK_ROWS,const size_t BLOCK_COLS,const size_t WARP_TILES_M, const size_t WARP_TILES_N,const size_t KS>
__global__ void wmmaSharememCKernel
(half *__restrict__ A, 
half *__restrict__ B, 
half *__restrict__ C, 
size_t M, size_t N, size_t K) 
{ 
   constexpr size_t SMEM_PAD = 8;  // 8 half = 16B
   constexpr size_t A_SMEM_STRIDE = WMMA_TILE_K + SMEM_PAD;   // 32 + 8 = 40 half
   constexpr size_t B_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // 128 + 8 = 136 half
   constexpr size_t C_SMEM_STRIDE = BLOCK_COLS + SMEM_PAD;   // store C in shared memory, no pad needed
   constexpr size_t S_A_ELEMS = KS * BLOCK_ROWS * A_SMEM_STRIDE;
   extern __shared__ half smem[];
   half (*s_a)[BLOCK_ROWS][A_SMEM_STRIDE] = reinterpret_cast<half (*)[BLOCK_ROWS][A_SMEM_STRIDE]>(smem);
   half (*s_b)[WMMA_TILE_K][B_SMEM_STRIDE] = reinterpret_cast<half (*)[WMMA_TILE_K][B_SMEM_STRIDE]>(smem + S_A_ELEMS);
   const size_t K_tiles = div_ceil(K, WMMA_K);
   //count of warps in a block
   const size_t tid = threadIdx.x;
   const size_t warp_id = tid / WARP_SIZE;
   const size_t lane_id = tid % WARP_SIZE;
   const size_t warp_m = warp_id / 2; //0,1,2,3
   const size_t warp_n = warp_id % 2; //0,1

   const size_t a_row = tid /4; //0-64
   const size_t a_col = (tid%4)*8; //read 8 half per thread, 4 threads read one row of A
   const size_t b_row = tid /16; //0-15
   const size_t b_col = (tid%16)*8; //read 8 half per thread, 16 threads read one row of B
   //read 2 tiles of K, read A need 4 iteration, read B need 2 iteration
   const size_t A_items = 4;
   const size_t B_items = 2;

      const size_t block_row_base =
         (blockIdx.z % 2) ? ((gridDim.y - blockIdx.y - 1) * BLOCK_ROWS) : (blockIdx.y * BLOCK_ROWS);
      const size_t block_col_base = (blockIdx.z * gridDim.x + blockIdx.x) * BLOCK_COLS;

      const size_t gmem_a_row = block_row_base + a_row;
      const size_t gmem_b_col = block_col_base + b_col;
   if(gmem_a_row >= M || gmem_b_col >= N) return;

   //set fragment C
   wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag[WARP_TILES_M][WARP_TILES_N];
   wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[KS-1][WARP_TILES_M];
   wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[KS-1][WARP_TILES_N];
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::fill_fragment(c_frag[i][j], 0.0f);
         }
   }

   //k = 0,1;
   {
      const size_t gmem_a_idx_base = K * gmem_a_row + a_col;
      const size_t gmem_b_idx_base = b_row * N + gmem_b_col;
      for(size_t i = 0;i<A_items;i++){
         const size_t gmem_a_idx = gmem_a_idx_base + i * WARP_PER_A_ROW * K;
         size_t smem_a_row = a_row + i*WARP_PER_A_ROW;
         uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[0][smem_a_row][a_col]);
         CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      }

      for(size_t i = 0;i<B_items;i++){
         const size_t gmem_b_idx = gmem_b_idx_base + i * WARP_PER_B_ROW * N;
         size_t smem_b_row = b_row + i*WARP_PER_B_ROW;
         uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[0][smem_b_row][b_col]);
         CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      }
      CP_ASYNC_COMMIT_GROUP();     
   }

   //k =2,3
   {
      const size_t gmem_a_idx_base = K * gmem_a_row + a_col + 2 * WMMA_K;
      const size_t gmem_b_idx_base = (2 * WMMA_K + b_row) * N + gmem_b_col;
      for(size_t i = 0;i<A_items;i++){
         const size_t gmem_a_idx = gmem_a_idx_base + i * WARP_PER_A_ROW * K;
         size_t smem_a_row = a_row + i*WARP_PER_A_ROW;
         uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[1][smem_a_row][a_col]);
         CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      }

      for(size_t i = 0;i<B_items;i++){
         const size_t gmem_b_idx = gmem_b_idx_base + i * WARP_PER_B_ROW * N;
         size_t smem_b_row = b_row + i*WARP_PER_B_ROW;
         uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[1][smem_b_row][b_col]);
         CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      }
      CP_ASYNC_COMMIT_GROUP();
   }

   CP_ASYNC_WAIT_GROUP(1);
   __syncthreads();
    
   //load tile 0 to register
   {
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[0][i], &s_a[0][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[0][j], &s_b[0][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }
   }

#pragma unroll
   for(size_t k = 4;k<K_tiles;k+=(KS-1)){
      int reg_store_idx = 1;
      int reg_load_idx = 0;
      size_t smem_idx_pre = ((k-4)/2)%3;
   //load tile k-3 to register, compute tile k-4, load tile k to shared memory
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[reg_store_idx][i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][WMMA_K], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[reg_store_idx][j], &s_b[smem_idx_pre][WMMA_K][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }

#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_load_idx][i], b_frag[reg_load_idx][j_s], c_frag[i][j_s]);
         }  
      }
      
      //load tile k & k+1 to shared memory
      int smem_idx = (k/2)%3;
      const size_t gmem_a_idx_base = K * gmem_a_row + k * WMMA_K + a_col;
      const size_t gmem_b_idx_base = (k * WMMA_K + b_row) * N + gmem_b_col;
      for(size_t i = 0;i<A_items;i++){
         const size_t gmem_a_idx = gmem_a_idx_base + i * WARP_PER_A_ROW * K;
         size_t smem_a_row = a_row + i*WARP_PER_A_ROW;
         uint32_t smem_a_ptr = __cvta_generic_to_shared(&s_a[smem_idx][smem_a_row][a_col]);
         CP_ASYNC_CG(smem_a_ptr, A+gmem_a_idx, 8*sizeof(half));
      }
      for(size_t i = 0;i<B_items;i++){
         const size_t gmem_b_idx = gmem_b_idx_base + i * WARP_PER_B_ROW * N;
         size_t smem_b_row = b_row + i*WARP_PER_B_ROW;
         uint32_t smem_b_ptr = __cvta_generic_to_shared(&s_b[smem_idx][smem_b_row][b_col]);
         CP_ASYNC_CG(smem_b_ptr, B+gmem_b_idx, 8*sizeof(half));
      }
      CP_ASYNC_COMMIT_GROUP();

      CP_ASYNC_WAIT_GROUP(1);
      __syncthreads();

      reg_store_idx = 0;
      reg_load_idx = 1;
      smem_idx_pre = ((k-2)/2)%3;
      
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[reg_store_idx][i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[reg_store_idx][j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }

#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_load_idx][i], b_frag[reg_load_idx][j_s], c_frag[i][j_s]);
         }  
      }
   }
   
   //K_tiles -3
   int reg_store_idx = 1;
   int reg_load_idx = 0;
   {
      size_t smem_idx_pre = ((K_tiles-4)/2)%3;

#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[reg_store_idx][i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][WMMA_K], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[reg_store_idx][j], &s_b[smem_idx_pre][WMMA_K][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      } 
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){  
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_load_idx][i], b_frag[reg_load_idx][j_s], c_frag[i][j_s]);
         }
      }
   }

   CP_ASYNC_WAIT_GROUP(0);
   __syncthreads();
   //last K_tiles -2 -1
   {
       reg_store_idx ^=1;
       reg_load_idx ^=1;
       int smem_idx_pre = ((K_tiles-2)/2)%3;
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[reg_store_idx][i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][0], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[reg_store_idx][j], &s_b[smem_idx_pre][0][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_load_idx][i], b_frag[reg_load_idx][j_s], c_frag[i][j_s]);
         }  
      }
      reg_store_idx ^=1;
      reg_load_idx ^=1;
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
         wmma::load_matrix_sync(a_frag[reg_store_idx][i], &s_a[smem_idx_pre][(warp_m * WMMA_M*WARP_TILES_M + i*WMMA_M)][WMMA_K], A_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t j = 0;j<WARP_TILES_N;j++){
         wmma::load_matrix_sync(b_frag[reg_store_idx][j], &s_b[smem_idx_pre][WMMA_K][warp_n * WMMA_N*WARP_TILES_N + j*WMMA_N], B_SMEM_STRIDE);
      }
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_load_idx][i], b_frag[reg_load_idx][j_s], c_frag[i][j_s]);
         }
      }
      
#pragma unroll
      for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            size_t j_s = (i % 2) ? (WARP_TILES_N - j - 1) : j;
            wmma::mma_sync(c_frag[i][j_s], a_frag[reg_store_idx][ i], b_frag[reg_store_idx][j_s], c_frag[i][j_s]);
         }
      }
   }

//    size_t c_row_base = block_row_base + warp_m * WMMA_M * WARP_TILES_M;
//    size_t c_col_base = block_col_base + warp_n * WMMA_N * WARP_TILES_N;
//    size_t gmem_c_idx = c_row_base * N + c_col_base;
//    //store the fragment to global memory
// #pragma unroll
//    for(size_t i = 0;i<WARP_TILES_M;i++){
// #pragma unroll
//          for(size_t j = 0;j<WARP_TILES_N;j++){
//             wmma::store_matrix_sync(&C[gmem_c_idx + i*WMMA_M*N
//             + j*WMMA_N], c_frag[i][j], N, wmma::mem_row_major);
//          }
//    }

    __syncthreads();

   half (*s_c)[C_SMEM_STRIDE] = reinterpret_cast<half (*)[C_SMEM_STRIDE]>(smem);
    
   size_t smem_c_row = warp_m * WMMA_M * WARP_TILES_M;
   size_t smem_c_col = warp_n * WMMA_N * WARP_TILES_N;
#pragma unroll
   for(size_t i = 0;i<WARP_TILES_M;i++){
#pragma unroll
         for(size_t j = 0;j<WARP_TILES_N;j++){
            wmma::store_matrix_sync(&s_c[smem_c_row + i * WMMA_M][smem_c_col + j * WMMA_N], c_frag[i][j], C_SMEM_STRIDE, wmma::mem_row_major);
         }
    }
    __syncthreads();

int row_sel = lane_id >> 4;
int lane16  = lane_id & 15;

size_t base_row = warp_id * 32;

#pragma unroll
for (int i = 0; i < 16; ++i) {
    int row = i * 2 + row_sel;                 // 0..31
    size_t g_row = block_row_base + base_row + row;

    half* srow = &s_c[base_row + row][0];
    half* grow = C + g_row * N + block_col_base;

    #pragma unroll
    for (int seg = 0; seg < 4; ++seg) {        // 4*32 half = 128 half
        int col = seg * 32 + lane16 * 2;       // 每 lane 读 2 half = 4B
        *reinterpret_cast<uint32_t*>(grow + col) =
            *reinterpret_cast<const uint32_t*>(srow + col);
    }
}
}

size_t initWmmaSharememC()
{
   constexpr size_t block_rows = 256;
   constexpr size_t block_cols = 128;
   constexpr size_t smem_pad = 8;
   constexpr size_t a_smem_stride = WMMA_TILE_K + smem_pad;
   constexpr size_t b_smem_stride = block_cols + smem_pad;
   constexpr size_t c_smem_stride = block_cols + smem_pad;
   constexpr size_t ks = 3;

   constexpr size_t s_ab_bytes =
      (ks * block_rows * a_smem_stride + ks * WMMA_TILE_K * b_smem_stride) * sizeof(half);
   constexpr size_t s_c_bytes = block_rows * c_smem_stride * sizeof(half);
   constexpr size_t smem_bytes = (s_ab_bytes > s_c_bytes) ? s_ab_bytes : s_c_bytes;

   int dev_id = 0;
   HGEMM_CHECK_CUDART_ERROR(cudaGetDevice(&dev_id));
   cudaDeviceProp dev_prop;
   HGEMM_CHECK_CUDART_ERROR(cudaGetDeviceProperties(&dev_prop, dev_id));

   HGEMM_CHECK_LE(smem_bytes, dev_prop.sharedMemPerBlockOptin);
   HGEMM_CHECK_CUDART_ERROR(cudaFuncSetAttribute(
      wmmaSharememCKernel<block_rows, block_cols, 4, 4, ks>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes));

   return smem_bytes;
}


void wmmaSharememC(half *A, half *B, half *C, size_t M, size_t N, size_t K)
{
   constexpr size_t block_rows = 256;
   constexpr size_t block_cols = 128;
   static size_t smem_bytes = initWmmaSharememC();

   dim3 block(BLOCK_SIZE);
   dim3 grid(BLOCK_STRIDE, div_ceil(M, block_rows), div_ceil(N, block_cols*BLOCK_STRIDE));
   wmmaSharememCKernel<block_rows, block_cols, 4, 4, 3><<<grid, block, smem_bytes>>>(A, B, C, M, N, K);
   HGEMM_CHECK_CUDART_ERROR(cudaGetLastError());
}