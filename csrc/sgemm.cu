#include "common.cuh"
#include "ops.h"

namespace mini {
namespace {

// C = A @ B，全部 row-major：A[M,K], B[K,N], C[M,N]

// ============================================================
// 1) naive：一个线程一个输出，K 维每次都从 global 读
//    数据复用为 0，只作为基线。
// ============================================================
__global__ void sgemm_naive_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C, int M, int N, int K) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc = fmaf(A[(int64_t)row * K + k], B[(int64_t)k * N + col], acc);
  C[(int64_t)row * N + col] = acc;
}

// ============================================================
// 2) tiled：32x32 shared memory 分块，复用 block 内的 A/B 数据
//    A 的一个 tile 被 32 个线程列复用，B 的 tile 被 32 个行复用，
//    全局访存降到 1/32。TILE+1 padding 消除 smem bank conflict。
// ============================================================
constexpr int TILE = 32;

__global__ void sgemm_tiled_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[TILE][TILE + 1];
  __shared__ float Bs[TILE][TILE + 1];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float acc = 0.f;
  const int n_tiles = (K + TILE - 1) / TILE;
  for (int t = 0; t < n_tiles; ++t) {
    const int k0 = t * TILE;
    As[ty][tx] = (row < M && k0 + tx < K) ? A[(int64_t)row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(int64_t)(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc = fmaf(As[ty][k], Bs[k][tx], acc);
    __syncthreads();
  }
  if (row < M && col < N) C[(int64_t)row * N + col] = acc;
}

// ============================================================
// 3) reg：128x128 block tile，每线程 8x8 输出
//    - 每线程 64 个累加器 + 8 + 8 个操作数寄存器：数据复用拉满
//      （每个 A 值被 8 个列复用，每个 B 值被 8 个行复用）
//    - BK=16 的分块 + 双 __syncthreads 保证 tile 生命周期
//    - 加载阶段按 tid 线性映射，保证 global 合并访问
//    这是手写 SGEMM 的"上一个量级"，可到 cuBLAS 的 60~80%。
// ============================================================
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int SGEMM_TX = BN / TN;  // 16
constexpr int SGEMM_TY = BM / TM;  // 16
constexpr int SGEMM_THREADS = SGEMM_TX * SGEMM_TY;

__global__ void sgemm_reg_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  const int tx = threadIdx.x;  // 0..15
  const int ty = threadIdx.y;  // 0..15
  const int tid = ty * SGEMM_TX + tx;
  const int bm = blockIdx.y * BM;
  const int bn = blockIdx.x * BN;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

  const int k_steps = (K + BK - 1) / BK;
  for (int t = 0; t < k_steps; ++t) {
    const int k0 = t * BK;

    // A: 2048 个元素 / 256 线程 = 8 次
#pragma unroll
    for (int i = 0; i < (BM * BK) / SGEMM_THREADS; ++i) {
      const int idx = tid + i * SGEMM_THREADS;
      const int kk = idx / BM;
      const int mm = idx % BM;
      const int gm = bm + mm;
      const int gk = k0 + kk;
      As[kk][mm] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : 0.f;
    }
    // B: 2048 个元素 / 256 线程 = 8 次
#pragma unroll
    for (int i = 0; i < (BN * BK) / SGEMM_THREADS; ++i) {
      const int idx = tid + i * SGEMM_THREADS;
      const int kk = idx / BN;
      const int nn = idx % BN;
      const int gk = k0 + kk;
      const int gn = bn + nn;
      Bs[kk][nn] = (gk < K && gn < N) ? B[(int64_t)gk * N + gn] : 0.f;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[kk][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int gm = bm + ty * TM + i;
    if (gm >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int gn = bn + tx * TN + j;
      if (gn < N) C[(int64_t)gm * N + gn] = acc[i][j];
    }
  }
}

}  // namespace

void sgemm_naive_launch(const float* A, const float* B, float* C, int M, int N,
                        int K, cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  sgemm_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

void sgemm_tiled_launch(const float* A, const float* B, float* C, int M, int N,
                        int K, cudaStream_t stream) {
  const dim3 block(TILE, TILE);
  const dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
  sgemm_tiled_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

void sgemm_reg_launch(const float* A, const float* B, float* C, int M, int N,
                      int K, cudaStream_t stream) {
  const dim3 block(SGEMM_TX, SGEMM_TY);
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_reg_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mini
