"""在线编译 CSRC 扩展并暴露统一接口。

本机没有 GPU 时 torch 缺失会直接报错，这是预期行为：
算子库的编译/运行都要在云 GPU 机器上做。
"""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_ROOT = Path(__file__).resolve().parents[2]
_CSRC = _ROOT / "csrc"
_SOURCES = [
    str(_CSRC / "rmsnorm.cu"),
    str(_CSRC / "softmax.cu"),
    str(_CSRC / "sgemm.cu"),
    str(_CSRC / "bindings.cpp"),
]

_ext = None


def ext():
    global _ext
    if _ext is None:
        _ext = load(
            name="mini_kernels",
            sources=_SOURCES,
            extra_cuda_cflags=["-O3", "-lineinfo"],
            extra_cflags=["-O3"],
            verbose=os.environ.get("MINI_VERBOSE", "0") == "1",
        )
    return _ext


def rmsnorm(x, residual, weight, eps=1e-6, variant="fused"):
    fn = {"naive": ext().rmsnorm_naive, "fused": ext().rmsnorm_fused}[variant]
    return fn(x, residual, weight, eps)


def rmsnorm_residual(x, residual, weight, eps=1e-6):
    """写回 residual stream 的版本（16 B/元素），返回 (y, residual_out)。"""
    return ext().rmsnorm_fused_residual(x, residual, weight, eps)


def softmax(x, variant="fused"):
    fn = {
        "naive": ext().softmax_naive,
        "fused": ext().softmax_fused,
        "online": ext().softmax_online,
    }[variant]
    return fn(x)


def sgemm(a, b, variant="reg"):
    fn = {
        "naive": ext().sgemm_naive,
        "tiled": ext().sgemm_tiled,
        "reg": ext().sgemm_reg,
    }[variant]
    return fn(a, b)
