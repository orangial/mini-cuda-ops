"""PyTorch 参考实现 + 误差检查。"""

import torch


def rmsnorm_ref(x, residual, weight, eps=1e-6):
    z = x + residual
    var = z.pow(2).mean(dim=-1, keepdim=True)
    return z * torch.rsqrt(var + eps) * weight


def softmax_ref(x):
    return torch.softmax(x, dim=-1)


def sgemm_ref(a, b):
    return torch.matmul(a, b)


def assert_close(name, got, expected, rtol=1e-4, atol=1e-5):
    if not torch.allclose(got, expected, rtol=rtol, atol=atol):
        diff = (got - expected).abs()
        idx = diff.argmax().item()
        raise AssertionError(
            f"{name} mismatch: max_abs_err={diff.max().item():.3e} "
            f"at flat_idx={idx} got={got.flatten()[idx].item():.6f} "
            f"expected={expected.flatten()[idx].item():.6f}"
        )


def rel_err(got, expected):
    denom = expected.abs().clamp_min(1e-6)
    return ((got - expected).abs() / denom).mean().item()
