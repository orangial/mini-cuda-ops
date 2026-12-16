#!/usr/bin/env bash
# 无 GPU 也能跑的纯编译检查：只编译 .cu（不含 torch 绑定），并打印寄存器/smem 用量。
# 用法：bash scripts/compile_check.sh [sm_120|sm_89|sm_80]
set -euo pipefail

cd "$(dirname "$0")/.."
ARCH="${1:-sm_89}"
NVCC="${NVCC:-nvcc}"
mkdir -p build/obj

for f in csrc/rmsnorm.cu csrc/softmax.cu csrc/sgemm.cu; do
  echo "==> $f"
  "$NVCC" -std=c++17 -O3 -lineinfo -arch="$ARCH" -I csrc -Xptxas -v \
    -c "$f" -o "build/obj/$(basename "${f%.cu}").o"
done

echo "compile OK for $ARCH"
