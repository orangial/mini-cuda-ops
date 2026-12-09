#!/usr/bin/env bash
# ncu profiling 模板。建议先跑一次 bench.py 让扩展编译好，再跑 ncu，避免把编译时间算进去。
# 用法：bash scripts/ncu.sh [rmsnorm|softmax|sgemm]
set -euo pipefail

cd "$(dirname "$0")/.."
OP="${1:-rmsnorm}"

case "$OP" in
  rmsnorm)
    ARGS="--op rmsnorm --rows 4096 --hidden 4096"
    KERNEL="fused_rmsnorm_vec4_kernel"
    ;;
  softmax)
    ARGS="--op softmax --rows 4096 --hidden 8192"
    KERNEL="softmax_fused_kernel"
    ;;
  sgemm)
    ARGS="--op sgemm --m 4096 --n 4096 --k 4096"
    KERNEL="sgemm_reg_kernel"
    ;;
  *)
    echo "unknown op: $OP"; exit 1
    ;;
esac

ncu --target-processes all \
    --kernel-name "regex:${KERNEL}" \
    --launch-skip 20 --launch-count 1 \
    --metrics \
gpu__time_duration.sum,\
dram__bytes_read.sum,\
dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread,\
launch__occupancy_limit_registers,\
sm__warps_active.avg.pct_of_peak_sustained_active \
    python benchmarks/bench.py $ARGS

# 想看更全的：把上面的 --metrics ... 换成 --set full，
# 然后 `ncu --import profile.ncu-rep --page details` 或用 Nsight Compute GUI 打开。
