"""正确性测试：所有变体 vs torch 参考实现。

在云 GPU 上跑：python -m pytest tests/test_correctness.py -v
"""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from kernels import cuda_ops, reference  # noqa: E402

# T4 等 sm_75 卡上 Triton 的 tl.dot 可能不支持，可用 SKIP_TRITON=1 跳过
if os.environ.get("SKIP_TRITON", "0") == "1":
    triton_ops = None
else:
    from kernels import triton_ops  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")


@pytest.mark.parametrize("rows,hidden", [(1, 512), (64, 1024), (128, 4096), (32, 8191)])
def test_rmsnorm(rows, hidden):
    torch.manual_seed(0)
    x = torch.randn(rows, hidden, device="cuda")
    r = torch.randn(rows, hidden, device="cuda")
    w = torch.randn(hidden, device="cuda")
    ref = reference.rmsnorm_ref(x, r, w)

    reference.assert_close("cuda naive", cuda_ops.rmsnorm(x, r, w, variant="naive"), ref)
    reference.assert_close("cuda fused", cuda_ops.rmsnorm(x, r, w, variant="fused"), ref)
    if triton_ops is not None:
        reference.assert_close("triton", triton_ops.rmsnorm(x, r, w), ref, rtol=1e-4, atol=1e-5)

    # 写回 residual 的版本（16 B/元素）：y 正确 + residual 更新正确
    y, r_out = cuda_ops.rmsnorm_residual(x, r, w)
    reference.assert_close("cuda fused+res/y", y, ref)
    reference.assert_close("cuda fused+res/residual", r_out, x + r, rtol=1e-5, atol=1e-6)
    if triton_ops is not None:
        y2, r_out2 = triton_ops.rmsnorm_residual(x, r, w)
        reference.assert_close("triton+res/y", y2, ref, rtol=1e-4, atol=1e-5)
        reference.assert_close("triton+res/residual", r_out2, x + r, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("rows,hidden", [(1, 128), (64, 1024), (256, 4096), (16, 8192)])
def test_softmax(rows, hidden):
    torch.manual_seed(0)
    x = torch.randn(rows, hidden, device="cuda") * 5.0
    ref = reference.softmax_ref(x)

    for variant in ("naive", "fused", "online"):
        reference.assert_close(f"cuda {variant}", cuda_ops.softmax(x, variant=variant), ref)
    if triton_ops is not None:
        reference.assert_close("triton", triton_ops.softmax(x), ref)


@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (256, 512, 64), (1000, 1000, 1000),
                                   (129, 257, 63)])
def test_sgemm(m, n, k):
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    ref = reference.sgemm_ref(a, b)

    for variant in ("naive", "tiled", "reg"):
        reference.assert_close(f"cuda {variant}", cuda_ops.sgemm(a, b, variant=variant), ref,
                               rtol=1e-3, atol=5e-2)
    if triton_ops is not None:
        reference.assert_close("triton", triton_ops.sgemm(a, b), ref, rtol=1e-3, atol=5e-2)
