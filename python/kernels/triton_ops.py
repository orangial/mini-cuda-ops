"""三个算子的 Triton 实现，用于和手写 CUDA 做同口径对比。

Triton 的价值不是"更快"，而是"用 20 行表达 CUDA 里 100 行的 tiling/向量化"，
同时能自动调 BLOCK/num_warps/num_stages。面试时用它来划出"手写 CUDA 的收益边界"。
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------- RMSNorm
@triton.jit
def _add_rmsnorm_kernel(X, R, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    z = x + r
    var = tl.sum(z * z, axis=0) / N
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * stride + cols, z * inv * w, mask=mask)


def rmsnorm(x, residual, weight, eps=1e-6):
    rows, H = x.shape
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK <= 4096 else 16
    _add_rmsnorm_kernel[(rows,)](x, residual, weight, y, x.stride(0), H, eps,
                                 BLOCK=BLOCK, num_warps=num_warps)
    return y


@triton.jit
def _add_rmsnorm_res_kernel(X, R, W, Y, ROUT, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    z = x + r
    var = tl.sum(z * z, axis=0) / N
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * stride + cols, z * inv * w, mask=mask)
    tl.store(ROUT + row * stride + cols, z, mask=mask)


def rmsnorm_residual(x, residual, weight, eps=1e-6):
    """写回 residual stream 的版本（16 B/元素），对应真实 LLM 的用法。"""
    rows, H = x.shape
    y = torch.empty_like(x)
    residual_out = torch.empty_like(residual)
    BLOCK = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK <= 4096 else 16
    _add_rmsnorm_res_kernel[(rows,)](x, residual, weight, y, residual_out,
                                     x.stride(0), H, eps, BLOCK=BLOCK,
                                     num_warps=num_warps)
    return y, residual_out


# ---------------------------------------------------------------- Softmax
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    denom = tl.sum(num, axis=0)
    tl.store(Y + row * stride + cols, num / denom, mask=mask)


def softmax(x):
    rows, H = x.shape
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK <= 4096 else 16
    _softmax_kernel[(rows,)](x, y, x.stride(0), H, BLOCK=BLOCK, num_warps=num_warps)
    return y


# ---------------------------------------------------------------- SGEMM
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                      num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                      num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8},
                      num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _matmul_kernel(A, B, C, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn,
                   stride_cm, stride_cn,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def sgemm(a, b):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _matmul_kernel[grid](a, b, c, M, N, K,
                         a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                         c.stride(0), c.stride(1))
    return c
