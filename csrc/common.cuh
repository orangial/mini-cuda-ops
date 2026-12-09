#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <math.h>

#define MINI_CUDA_CHECK(call) \
  do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
      std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                   cudaGetErrorString(err__), __FILE__, __LINE__); \
      std::exit(EXIT_FAILURE); \
    } \
  } while (0)
  namespace mini {
  constexpr int kWarpSize = 32;

  __device__ __forceinline__ float warp_sum(float v){
    #pragma unroll
    for(int o = kWarpSize / 2; o > 0 ;o >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, o);
      return v;
    }
    __device__ __forceinline__ float warp_max(float v){
      #pragma unroll
      for(int o = kWarpSize / 2; o > 0 ;o >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
      return v;
    }
    // block 内归约：先把每个warp结果写进scratch，再由warp 0 收口。
    // scratch 至少要 BLOCK/32 个 float。返回值对所有线程一致。
template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* scratch){
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) scratch[wid] = v;
  __syncthreads();//每一个warp的sum被写入scratch，等待其他warp的sum被写入scratch
  v = (threadIdx.x < BLOCK / kWarpSize) ? scratch[threadIdx.x] : 0.f;
  v = warp_sum(v);
  if (threadIdx.x == 0) scratch[0] = v;
  __syncthreads();
  return scratch[0];
}
template <int BLOCK>
__device__ __forceinline__ float block_max(float v, float* scratch) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int wid = threadIdx.x >> 5;
  v = warp_max(v);
  if (lane == 0) scratch[wid] = v;
  __syncthreads();
  v = (threadIdx.x < BLOCK / kWarpSize) ? scratch[threadIdx.x] : -INFINITY;
  v = warp_max(v);
  if (threadIdx.x == 0) scratch[0] = v;
  __syncthreads();
  return scratch[0];
}

}  // namespace mini