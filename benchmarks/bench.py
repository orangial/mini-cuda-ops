"""统一 benchmark：CUDA Event 计时 + 有效带宽/TFLOPS + 占峰值比例，输出 markdown。

用法示例：
  python benchmarks/bench.py --op rmsnorm --rows 4096 --hidden 4096
  python benchmarks/bench.py --op softmax --rows 4096 --hidden 8192
  python benchmarks/bench.py --op sgemm --m 4096 --n 4096 --k 4096
  python benchmarks/bench.py --op all

峰值带宽/算力默认按 GPU 型号猜，可用 --peak-bw / --peak-tflops 覆盖。
"""

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from miniops import cuda_ops, reference, triton_ops  # noqa: E402

# GB/s（理论峰值，实际可达一般 80~90%）
PEAK_BW = {
    "4090": 1008.0,
    "4080": 717.0,
    "3090": 936.0,
    "a100": 1555.0,   # 40GB 版；80GB 版是 2039
    "a800": 2039.0,
    "h100": 3350.0,
    "t4": 320.0,
    "v100": 900.0,
}
# FP32 TFLOPS（不含 TF32 Tensor Core）
PEAK_TFLOPS_FP32 = {
    "4090": 82.6,
    "4080": 48.7,
    "3090": 35.6,
    "a100": 19.5,
    "a800": 19.5,
    "h100": 66.9,
    "t4": 8.1,
    "v100": 15.7,
}


def guess(name: str, table: dict, default: float) -> float:
    low = name.lower()
    for key, value in table.items():
        if key in low:
            return value
    return default


def bench(fn, warmup=20, rep=100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep


def render(title: str, headers, rows):
    lines = [f"### {title}", "", "| " + " | ".join(headers) + " |",
             "| :--- | " + " | ".join("---:" for _ in headers[1:]) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    text = "\n".join(lines)
    print(text + "\n")
    return text


def run_rmsnorm(args, peak_bw):
    rows, H = args.rows, args.hidden
    torch.manual_seed(0)
    x = torch.randn(rows, H, device="cuda")
    residual = torch.randn(rows, H, device="cuda")
    weight = torch.randn(H, device="cuda")
    ref = reference.rmsnorm_ref(x, residual, weight)
    ref_res = x + residual

    # 每个版本的"真实理论访存"，按元素计（weight 每行读一次但会被 L2 挡住，忽略）
    #   torch      : z=x+r 写回 + (pow)读z写p + (mean)读p + mul 读z 写y ≈ 5~6 趟，无单一理论值
    #   naive      : add(2读+1写=12) + sumsq(1读=4) + normalize(1读z+1读w+1写=12) = 28
    #   fused      : 读 x + 读 residual + 写 y = 12
    #   fused+res  : 再加写回 z = x + residual = 16
    variants = [
        ("torch", lambda: reference.rmsnorm_ref(x, residual, weight), None),
        ("cuda naive", lambda: cuda_ops.rmsnorm(x, residual, weight, variant="naive"), 28),
        ("cuda fused", lambda: cuda_ops.rmsnorm(x, residual, weight, variant="fused"), 12),
        ("cuda fused+res", lambda: cuda_ops.rmsnorm_residual(x, residual, weight), 16),
        ("triton", lambda: triton_ops.rmsnorm(x, residual, weight), 12),
        ("triton+res", lambda: triton_ops.rmsnorm_residual(x, residual, weight), 16),
    ]

    for name, fn, bytes_per_elem in variants:
        out = fn()
        if bytes_per_elem == 16:
            y, r_out = out
            reference.assert_close(f"rmsnorm/{name}/y", y, ref, rtol=1e-4, atol=1e-5)
            reference.assert_close(f"rmsnorm/{name}/residual", r_out, ref_res,
                                   rtol=1e-5, atol=1e-6)
        else:
            reference.assert_close(f"rmsnorm/{name}", out, ref, rtol=1e-4, atol=1e-5)

    table = []
    for name, fn, bpe in variants:
        ms = bench(fn)
        if bpe is None:
            table.append((name, "—", f"{ms:.4f}", "—", "—"))
        else:
            nbytes = rows * H * bpe
            gbs = nbytes / (ms * 1e-3) / 1e9
            table.append((name, bpe, f"{ms:.4f}", f"{gbs:.1f}", f"{gbs / peak_bw * 100:.1f}%"))
    return render(f"Fused Add+RMSNorm rows={rows} hidden={H} fp32",
                  ["版本", "访存 (B/元素)", "耗时 (ms)", "有效带宽 (GB/s)", "占峰值带宽"],
                  table)


def run_softmax(args, peak_bw):
    rows, H = args.rows, args.hidden
    torch.manual_seed(0)
    x = torch.randn(rows, H, device="cuda") * 3.0
    ref = reference.softmax_ref(x)

    nbytes = rows * H * 4 * 2  # 1 读 + 1 写
    variants = [
        ("torch", lambda: reference.softmax_ref(x)),
        ("cuda naive", lambda: cuda_ops.softmax(x, variant="naive")),
        ("cuda fused", lambda: cuda_ops.softmax(x, variant="fused")),
        ("cuda online", lambda: cuda_ops.softmax(x, variant="online")),
        ("triton", lambda: triton_ops.softmax(x)),
    ]
    for name, fn in variants:
        reference.assert_close(f"softmax/{name}", fn(), ref, rtol=1e-4, atol=1e-6)

    out = []
    for name, fn in variants:
        ms = bench(fn)
        gbs = nbytes / (ms * 1e-3) / 1e9
        out.append((name, f"{ms:.4f}", f"{gbs:.1f}", f"{gbs / peak_bw * 100:.1f}%"))
    return render(f"Softmax rows={rows} hidden={H} fp32",
                  ["版本", "耗时 (ms)", "有效带宽 (GB/s)", "占峰值带宽"], out)


def _matmul_tf32(a, b):
    """用 TF32 张量核心跑 cuBLAS，作为 triton（同为 TF32）的公平对照。"""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def run_sgemm(args, peak_tflops):
    M, N, K = args.m, args.n, args.k
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda")
    b = torch.randn(K, N, device="cuda")
    ref = reference.sgemm_ref(a, b)

    flops = 2 * M * N * K
    variants = [
        ("cublas", lambda: reference.sgemm_ref(a, b)),
        ("cuda naive", lambda: cuda_ops.sgemm(a, b, variant="naive")),
        ("cuda tiled", lambda: cuda_ops.sgemm(a, b, variant="tiled")),
        ("cuda reg", lambda: cuda_ops.sgemm(a, b, variant="reg")),
        ("triton", lambda: triton_ops.sgemm(a, b)),
        ("cublas (tf32)", lambda: _matmul_tf32(a, b)),
    ]
    # Triton 的 tl.dot 在 fp32 输入下默认走 TF32，K=4096 累加后绝对误差可达 O(1e-1)；
    # 小幅值元素（期望≈0）会被 atol 卡住，因此只对该变体放宽容差。
    tolerances = {"triton": dict(rtol=5e-3, atol=5e-1),
                  "cublas (tf32)": dict(rtol=5e-3, atol=5e-1)}
    for name, fn in variants:
        tol = tolerances.get(name, dict(rtol=1e-3, atol=5e-2))
        reference.assert_close(f"sgemm/{name}", fn(), ref, **tol)

    base = bench(variants[0][1])
    out = []
    for name, fn in variants:
        ms = bench(fn, warmup=10, rep=50)
        tflops = flops / (ms * 1e-3) / 1e12
        out.append((name, f"{ms:.4f}", f"{tflops:.1f}",
                    f"{tflops / peak_tflops * 100:.1f}%", f"{base / ms * 100:.1f}%"))
    return render(f"SGEMM M={M} N={N} K={K} fp32",
                  ["版本", "耗时 (ms)", "TFLOPS", "占 FP32 峰值", "相对 cuBLAS"], out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--op", default="all", choices=["rmsnorm", "softmax", "sgemm", "all"])
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--m", type=int, default=4096)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--k", type=int, default=4096)
    p.add_argument("--peak-bw", type=float, default=None, help="峰值带宽 GB/s")
    p.add_argument("--peak-tflops", type=float, default=None, help="FP32 峰值 TFLOPS")
    args = p.parse_args()

    name = torch.cuda.get_device_name(0)
    env_bw = float(os.environ.get("PEAK_BW", 0) or 0)
    env_tf = float(os.environ.get("PEAK_TFLOPS", 0) or 0)
    peak_bw = args.peak_bw or env_bw or guess(name, PEAK_BW, 1000.0)
    peak_tflops = args.peak_tflops or env_tf or guess(name, PEAK_TFLOPS_FP32, 30.0)
    print(f"# device: {name} | 假设峰值带宽 {peak_bw} GB/s | 假设 FP32 峰值 {peak_tflops} TFLOPS\n")

    if args.op in ("rmsnorm", "all"):
        run_rmsnorm(args, peak_bw)
    if args.op in ("softmax", "all"):
        run_softmax(args, peak_bw)
    if args.op in ("sgemm", "all"):
        run_sgemm(args, peak_tflops)


if __name__ == "__main__":
    main()
