# mini-cuda-ops

面向 LLM 推理的三类核心算子（**Add+RMSNorm / Softmax / SGEMM**）的手写 CUDA 实现。

每个算子提供「朴素 → 优化」多级版本，并与 PyTorch、Triton 做同口径对比，配套正确性用例、CUDA Event 计时与有效带宽 / TFLOPS 量化。

目的不是"跑通"，而是能回答：**这个 kernel 是访存受限还是计算受限、每一步优化的收益来自哪里、离手写上限还差什么。**

## 实测结果

测试环境：`RTX 5070 Ti Laptop` / Python 3.13 / torch (CUDA 13.0) / fp32

> 峰值带宽与 FP32 峰值算力是**占位估计**（cuBLAS 实测已超过该估计），因此下表只报告**倍率**与**有效带宽**，不报告"占峰值百分比"。原始输出见 [docs/bench_result.txt](docs/bench_result.txt)。

### Fused Add + RMSNorm（rows=4096, hidden=4096）

| 版本 | 访存 (B/元素) | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: | ---: |
| torch (`add` + `rms_norm`) | — | 1.6592 | — | 1.00× |
| cuda naive（3 kernel） | 28 | 0.8972 | 523.6 | 1.85× |
| **cuda fused** | **12** | **0.4250** | 473.7 | **3.90×** |
| cuda fused+res | 16 | 0.6022 | 445.7 | 2.76× |
| triton | 12 | 0.4404 | 457.2 | 3.77× |
| triton+res | 16 | 0.6208 | 432.4 | 2.67× |

### Softmax（rows=4096, hidden=4096）

| 版本 | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: |
| torch.softmax | 0.2910 | 461.2 | 1.00× |
| cuda naive（3 kernel） | 0.8804 | 152.4 | 0.33× |
| cuda fused | 0.3724 | 360.4 | 0.78× |
| **cuda online** | 0.3655 | 367.2 | 0.80× |
| triton | 0.3691 | 363.6 | 0.79× |

### SGEMM（M=N=K=4096）

| 版本 | 耗时 (ms) | TFLOPS | 相对 cuBLAS | 相对 naive |
| :--- | ---: | ---: | ---: | ---: |
| cublas (fp32) | 7.5678 | 18.2 | 100% | 11.8× |
| cuda naive | 89.1647 | 1.5 | 8.5% | 1.00× |
| cuda tiled（32×32） | 86.7471 | 1.6 | 8.7% | 1.03× |
| cuda reg（128×128, 8×8） | 18.0555 | 7.6 | 41.9% | 4.94× |
| triton（autotune） | 12.2133 | 11.3 | 62.0% | 7.30× |

## 四个结论

**1. fusion 的收益是"字节更少"，不是"带宽更高"。**

`naive` 的有效带宽 523.6 GB/s 反而**高于** `fused` 的 473.7 GB/s —— 三个简单 kernel 各自都能拉出很高的瞬时带宽。但 `fused` 少搬 57% 的字节（28 → 12 B/元素），所以总时间仍是它的 0.47 倍。

这条反直觉的观察是理解 Roofline 的关键：**时间 = 字节 / 带宽**，优化可以作用在两个因子上，而 fusion 作用在分子。

**2. Softmax 融合省掉一次 HBM 往返，但仍比 PyTorch 慢 28%。**

三 kernel 版要落中间矩阵 `e`（约 3 趟 N），融合版压到 2 趟，提速 2.4×。剩下的差距来自两处实现细节：

- 用的是标量 `float` 加载，不是 `float4`
- 用了两次 block 级归约，即两次 `__syncthreads()`

下一步明确：向量化 + 当 `H ≤ 1024` 时退化成纯 warp 归约（免去跨 warp 同步）。

**3. `tiled` 几乎没比 `naive` 快，这是一个保留在仓库里的失败实验。**

86.75 ms vs 89.16 ms，只快 2.7%。原因：32×32 tile、256 线程下每个线程只有 4 个输出，K 维每轮要读 2 次 shared memory 只换 4 次 FMA，**算术强度没有真正提升**，于是瓶颈从 global 访存平移到 shared memory 带宽。

对比 `reg` 版（每线程 8×8=64 个输出、每次 smem 读复用 8 次）达到 4.94×，说明：**分块必须和寄存器分块一起做才有意义**。这个对照比只展示成功案例更能说明问题。

**4. 寄存器分块是一次明确的取舍。**

`reg` 版编译出来是 **130 个寄存器/线程、16384 B smem、0 spill**，因此每个 SM 只能驻留 1 个 block，占用率约 25%。这里选择"低占用率 + 不 spill"，因为 spill 会退到 local memory，代价远大于低占用率。

## 正确性覆盖

12 组用例，专门覆盖容易翻车的形状：

| 形状 | 覆盖的问题 |
| :--- | :--- |
| `H = 8191`（非 4 的倍数） | 走标量回退路径，验证 `float4` 分支的守卫 |
| `H = 128 < BLOCK=256` | 整段 warp 空转，验证 `-INFINITY` 参与运算不产生 NaN |
| `129 × 257 × 63` | SGEMM 的 M/N/K 均非 128 倍数，验证边界分支 |
| `4096 × 4096` | 主路径性能 |

## 快速开始

```bash
pip install -r requirements.txt

# 1) 纯编译检查（不需要 GPU，仅有 CUDA toolkit 即可）
bash scripts/compile_check.sh sm_89

# 2) 正确性（需要 GPU）
python -m pytest tests/test_correctness.py -v

# 3) 基准（首次运行会在线编译扩展，约 1~2 分钟）
python benchmarks/bench.py --op all
```

首次运行请按显卡设置架构，避免 JIT 编到错误目标：

```bash
export TORCH_CUDA_ARCH_LIST=8.9    # 4090；A100 用 8.0；T4 用 7.5
```

## 目录结构

```
csrc/
  common.cuh     # warp shuffle / block 两级归约、CUDA 错误检查
  ops.h          # 9 个 launcher 声明（.cu 与 pybind11 之间的唯一契约）
  rmsnorm.cu     # naive(3 kernel) / fused(12B) / fused+res(16B)
  softmax.cu     # naive(3 kernel) / fused(smem) / online(running max)
  sgemm.cu       # naive / 32x32 tiling / 128x128+8x8 register tiling
  bindings.cpp   # pybind11 绑定：Tensor -> 裸指针，参数校验
python/kernels/
  cuda_ops.py    # torch.utils.cpp_extension 在线编译 + variant 分发
  triton_ops.py  # Triton 实现（与手写 CUDA 同口径对比）
  reference.py   # torch 参考实现 + 误差检查
benchmarks/bench.py        # CUDA Event 计时、带宽/TFLOPS、markdown 输出
tests/test_correctness.py  # 12 组用例
scripts/compile_check.sh   # nvcc -c + -Xptxas -v，无 GPU 也能查寄存器/spill
docs/bench_result.txt      # 原始基准输出
```

设计约束：**`.cu` 不 include torch**，`ops.h` 只暴露裸指针 + `cudaStream_t`。因此 kernel 层可以在无 GPU、无 PyTorch 的机器上独立编译验证。

## 12 B 还是 16 B

`rmsnorm` 的访存口径是面试最容易被追问的点，两个版本都实装：

| 版本 | 读写构成 | B/元素 |
| :--- | :--- | ---: |
| `rmsnorm_fused` | 读 x + 读 residual + 写 y | 12 |
| `rmsnorm_fused_residual` | 上述三项 + 写回 `x + residual` | 16 |

真实 LLM（Llama / Qwen）里，下一层残差连接要用到更新后的 residual stream，所以量产实现是 **16 B**。本仓库两者都测，benchmark 的"访存"列与 kernel 实际读写的字节严格一一对应。

torch 那一行不填访存：`z=x+r` → `pow` → `mean` → `rsqrt` → `mul` 是多次 kernel 往返，没有单一理论字节数，硬折算一个值只会造成口径混用。

## 已知限制

- **未运行 ncu**：WSL 与 Colab 均缺少 performance counter 权限，瓶颈判断基于理论访存推算与有效带宽交叉验证，不是实测 counter
- 峰值常数是估计值，所以不报告"占峰值 %"
- `softmax` 未做向量化（结论 2）
- `sgemm` 的 `tiled` 未优化，作为对照实验保留（结论 3）

## 调试记录：三类典型缺陷

按发现阶段排列，这三类恰好覆盖了 CUDA 工程中最常见的坑：

| 阶段 | 缺陷 | 症状 |
| :--- | :--- | :--- |
| 编译期 | 预处理指令拼写、`reinterpret_cast` 目标类型错误、模板实参缺失 | 直接报错，最容易被发现 |
| 链接期 | `.cu` 里 launcher 定义在 `namespace mini`，头文件却声明在全局 | 编译通过、`import` 时 `undefined symbol: _Z16...`（全局符号）而非 `_ZN4mini16...` |
| 运行期 | 行宽小于 block 时，空 warp 的 `m = -INFINITY` 让 `exp(m - M)` 算出 `inf - inf` | 整行输出 NaN，且只在 `H < BLOCK` 的形状上复现 |

第三类的判据值得记下来：凡是 `for (i = threadIdx.x; i < N; i += BLOCK)` 后面跟归约的 kernel，都要问一句"N < BLOCK 时，没进循环的线程其初值参与运算会发生什么"。

## 后续方向

1. Softmax 向量化 + 单次归约（补齐与 PyTorch 的差距）
2. 修 `tiled` 的算术强度问题，或改为 K 维展开 + `cp.async`
3. 把 Fused Add+RMSNorm 接进最小 Transformer block，测端到端收益
4. Decode 阶段 GEMV / 小 batch GEMM（访存受限，与 SGEMM 完全不同的优化套路）
