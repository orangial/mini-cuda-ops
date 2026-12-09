#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// .cu 与 pybind11 之间的边界：只暴露纯 CUDA 接口（裸指针 + stream），
// 这样 .cu 文件可以完全脱离 torch 单独用 nvcc 编译检查。

namespace mini {

// ---------------- Fused Add + RMSNorm ----------------
// y = (x + residual) * rsqrt(mean((x+residual)^2, -1) + eps) * weight
// 临时缓冲：tmp_z (rows*H), tmp_sum (rows)
void rmsnorm_naive_launch(const float* x, const float* residual,
                          const float* weight, float* y, float* tmp_z,
                          float* tmp_sum, int rows, int H, float eps,
                          cudaStream_t stream);

// residual_out == nullptr：只写 y，理论访存 12 B/元素（读 x + 读 residual + 写 y）
// residual_out != nullptr：额外写回 (x + residual)，理论访存 16 B/元素
//   真实 LLM 中 residual stream 要传给下一层，走的就是 16 B 这条路
void rmsnorm_fused_launch(const float* x, const float* residual,
                          const float* weight, float* y, float* residual_out,
                          int rows, int H, float eps, cudaStream_t stream);

// ---------------- Softmax（按行，最后一维）----------------
// 临时缓冲：tmp_exp (rows*H), tmp_max (rows), tmp_sum (rows)
void softmax_naive_launch(const float* x, float* tmp_exp, float* tmp_max,
                          float* tmp_sum, float* y, int rows, int H,
                          cudaStream_t stream);

void softmax_fused_launch(const float* x, float* y, int rows, int H,
                          cudaStream_t stream);

void softmax_online_launch(const float* x, float* y, int rows, int H,
                           cudaStream_t stream);

// ---------------- SGEMM: C = A @ B，全部 row-major ----------------
// A: [M, K], B: [K, N], C: [M, N]
void sgemm_naive_launch(const float* A, const float* B, float* C, int M, int N,
                        int K, cudaStream_t stream);

void sgemm_tiled_launch(const float* A, const float* B, float* C, int M, int N,
                        int K, cudaStream_t stream);

void sgemm_reg_launch(const float* A, const float* B, float* C, int M, int N,
                      int K, cudaStream_t stream);

}  // namespace mini
