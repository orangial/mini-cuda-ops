# mini-cuda-ops

面向 LLM 推理的三类核心算子（**Add+RMSNorm / Softmax / SGEMM**）的手写 CUDA 实现。

每个算子提供「朴素 → 优化」多级版本，并与 PyTorch、Triton 做同口径对比，配套正确性用例、CUDA Event 计时与有效带宽 / TFLOPS 量化。

目的不是"跑通"，而是能回答：**这个 kernel 是访存受限还是计算受限、每一步优化的收益来自哪里、离手写上限还差什么。**

## 三个结论

**1. 融合的收益是"字节更少"，不是"带宽更高"。**

`naive` 版名义有效带宽 481 GB/s（扣掉被 L2 挡住的 `weight` 读之后约 412 GB/s），反而**高于** `fused` 的 396 GB/s —— 三个各自独立的简单 kernel 都能把带宽拉得很高。但 `fused` 少搬 57% 的字节（28 → 12 B/元素），于是总时间仍是它的 0.52 倍。

优化作用在 `时间 = 字节 / 带宽` 的**分子**上，这一条比"fusion 让带宽变高"准确得多，也是面试里最容易被追问的地方。

**2. 手写 fp32 SGEMM 的天花板不在 tiling，在 Tensor Core。**

寄存器分块版做到 6.3 TFLOPS，是 cuBLAS fp32 的 39.4%、naive 的 4.36 倍；但 Triton 走 `tl.dot`（fp32 输入默认 TF32 张量核心）拿到 24.1 TFLOPS，**是 cuBLAS TF32 的 97.5%**。

差距不在 tiling 手法：cuBLAS 把 CUDA Core 用满也只有 16.0 TFLOPS，而 TF32 张量核心给到 24.7 —— 那是另一套硬件单元。想追平只能换算法路径（`wmma` / MMA + 半精度），继续调 fp32 的 block 尺寸是在错的维度上优化。

**3. 单个融合点在真实模型里救不了端到端，这是 Amdahl 决定的。**

Qwen3-0.6B 共 28 层，每层融合只省 21 µs，理论上限 `28 × 21 µs ≈ 0.59 ms`，占 prefill 76.6 ms 的 **0.77%**。5 次独立运行实测均值省 `0.53 ms / +0.70%`，已经吃满了这部分上限。

要继续往前，只能扩大融合面（Attention / MLP 内部），而不是把这一层再优化 10%。

## 实测环境

| 项 | 值 |
| :--- | :--- |
| GPU | NVIDIA RTX 5060 Ti 16 GB（sm_120） |
| 驱动 / CUDA | CUDA 12.8（V12.8.93） |
| Python / torch | 3.12.13 / 2.10.0+cu128 |
| 精度 | fp32 |
| 假设峰值 | 448 GB/s、23 TFLOPS（`--peak-bw 448 --peak-tflops 23`） |

原始输出：[docs/bench_result.txt](docs/bench_result.txt)（本次）、[docs/bench_result_5070ti_laptop.txt](docs/bench_result_5070ti_laptop.txt)（上一代笔记本卡，仅作跨卡对照）。

## 结果

### Fused Add + RMSNorm（rows=4096, hidden=4096）

| 版本 | 访存 (B/元素) | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: | ---: |
| torch (`add` + `rms_norm`) | — | 1.6694 | — | 1.00× |
| cuda naive（3 kernel） | 28 | 0.9763 | 481.1 | 1.71× |
| **cuda fused** | **12** | **0.5086** | 395.9 | **3.28×** |
| cuda fused+res | 16 | 0.7007 | 383.1 | 2.38× |
| triton | 12 | 0.5095 | 395.1 | 3.28× |
| triton+res | 16 | 0.7038 | 381.4 | 2.37× |

`fused` 与 `triton` 差 0.2%，说明这条路径已经压到访存受限的极限。

### Softmax（rows=4096, hidden=4096）

| 版本 | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: |
| torch.softmax | 0.3444 | 389.7 | 1.00× |
| cuda naive（3 kernel） | 0.8618 | 155.7 | 0.40× |
| **cuda fused** | **0.3467** | 387.1 | **0.99×** |
| cuda online | 0.3517 | 381.6 | 0.98× |
| triton | 0.3476 | 386.2 | 0.99× |

向量化之后 `fused` 已经**追平 torch（99.3%）**，与 Triton 同级。`naive` 那 155.7 GB/s 是"按 1 读 1 写折算"的偏低口径 —— 它实际要搬约 20 B/元素，真实带宽约 389 GB/s，和 `fused` 一样，只是字节多了 2.5 倍。

### SGEMM（M=N=K=4096）

| 版本 | 耗时 (ms) | TFLOPS | 相对 cuBLAS fp32 | 相对 naive |
| :--- | ---: | ---: | ---: | ---: |
| cublas (fp32) | 8.6165 | 16.0 | 1.00× | 11.1× |
| **cublas (tf32)** | **5.5691** | **24.7** | **1.55×** | **17.1×** |
| cuda naive | 95.3040 | 1.4 | 0.09× | 1.00× |
| cuda tiled（32×32） | 110.2675 | 1.2 | 0.08× | 0.86× |
| cuda reg（128×128, 8×8） | 21.8697 | 6.3 | 0.39× | 4.36× |
| triton（autotune） | 5.7115 | 24.1 | 1.51× | 16.7× |

两个关键读法：

- `triton` 比 cuBLAS **fp32** 快 1.5 倍，不是 Triton 更会写 GEMM，而是它默认用了 TF32 —— 公平对照是 `cublas (tf32)`，`triton` 是它的 **97.5%**。
- `tiled` 比 `naive` **慢 15.7%**，这是一个刻意保留在仓库里的负收益实验，下面单独归因。

### 为什么不再报"占峰值 %"

`naive` 的 481.1 GB/s 折算后是 107.4%，`triton` 的 24.1 TFLOPS 折算后是 104.7% —— 都超过理论峰值，这不是测错，而是**口径**问题：

- **RMSNorm 的名义字节含了 `weight`**：4096 个 float = 16 KB，被 4096 行反复读，全程命中 L2，不产生 HBM 流量。按 28 → 24 B/元素（扣掉 `weight`）折算，真实带宽约 412 GB/s，即峰值的 92%。
- **Triton 走的是 TF32 张量核心**，和"fp32 峰值 23 TFLOPS"不是同一个硬件单元，除它没有意义。

与其给一个会超过 100% 的百分比，不如只报**有效带宽 / 倍率**这两个可交叉验证的量，再把口径讲清楚。

## 结论展开

### 1. fusion 的收益全部来自字节数

| | B/元素 | 耗时 (ms) | 字节比 | 时间比 |
| :--- | ---: | ---: | ---: | ---: |
| naive（3 kernel） | 28 | 0.9763 | 1.00× | 1.00× |
| fused | 12 | 0.5086 | 0.43× | 0.52× |

字节降到 43%、时间降到 52%。差值就是带宽利用率实际略降的代价：`fused` 在同一个 kernel 里既要归约又要归一化，L2 复用机会比三个独立流式 kernel 少，396 vs 412 GB/s。

**所以 fusion 是"用一点带宽效率换一大截字节数"，赚的是净差。**

### 2. 减少字节与减少指令是两个独立杠杆

Softmax 两件事分开做，各自兑现：

| 版本 | 耗时 (ms) | 相对 naive | 差在哪 |
| :--- | ---: | ---: | :--- |
| naive（3 kernel，落中间矩阵 `e`） | 0.8618 | 1.00× | 3 趟 HBM |
| fused + `float4`（当前版本） | 0.3467 | 2.49× | 1 趟 HBM + 1/4 指令 |

两个杠杆各自的作用要看编译产物：融合把 3 趟压成 1 趟（省字节），向量化把访存指令从 4 B 提到 16 B —— `H % 4 == 0` 时走 vec4 路径（否则回退标量），**39 寄存器、0 spill**，SASS 里能看到 `LDG.E.128` / `STG.E.128`。

只做前者时 `fused` 在上一代卡上比 torch 慢 28%；两者都做完，本卡上已经落在 1% 以内（0.3467 vs 0.3444），与 Triton 同级。**减少字节与减少指令是两件事，缺一个都追不平 torch。**

`online`（running max 重标定）31 寄存器、272 B smem，理论上一趟即可，实测 0.3517 ms 略慢于 `fused` —— 因为多出来的 `exp` 重标定次数抵掉了少存一趟的收益。**保留它是因为它才是 attention 里真正该用的形态**（无法预知行内最大值）。

### 3. `tiled` 负收益：分块不配寄存器复用等于白做

`tiled` 是 32×32 tile、256 线程，每线程只有 4 个输出。K 维每轮要读 2 次 shared memory 才换 4 次 FMA，**算术强度没有真正提升**，瓶颈从 global 访存平移到 smem 带宽：

| 版本 | 每线程输出 | 每次 smem 读的 FMA 数 | 寄存器 | smem | 耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| naive | 1 | 0（直接读 global） | 37 | 0 | 95.3040 |
| tiled（32×32） | 4 | 2 | 38 | 8448 B | 110.2675 |
| reg（128×128, 8×8） | 64 | 8 | **134** | 16384 B | 21.8697 |

`reg` 把每线程输出提到 64，smem 读的复用次数从 2 提到 8，才拿到 4.36 倍。**"用了 shared memory" 本身不是优化，能提高算术强度才是。**

`reg` 的代价也明确：134 寄存器 → 每 SM 只能驻留 1 个 block、占用率约 25%。这里选"低占用率 + 0 spill"，因为 spill 会退到 local memory，代价远大于低占用率。

## 端到端：Qwen3-0.6B（Amdahl 复盘）

`benchmarks/bench_e2e.py` 把每层 **attention 输出 + residual + `post_attention_layernorm`** 换成 CUDA `rmsnorm_residual`；`input_layernorm`、attention、MLP 保持 HF 原实现，fp32 加载。

**正确性**：prefill logits `max_abs_diff = 8.899e-05`，融合是数值等价的。

**Prefill（1 次单跑 + 4 次重复，共 5 次独立运行）**

| 运行 | HF 基线 (ms) | CUDA fused (ms) | 提升 | 绝对节省 |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 76.629 | 76.058 | +0.75% | 0.57 ms |
| 2 | 76.745 | 76.128 | +0.81% | 0.62 ms |
| 3 | 76.827 | 76.186 | +0.84% | 0.64 ms |
| 4 | 76.659 | 76.862 | −0.27% | −0.20 ms |
| 5 | 77.207 | 76.177 | +1.35% | 1.03 ms |
| **均值** | 76.81 | 76.28 | **+0.70%** | **0.53 ms** |

**Amdahl 对账**：Qwen3-0.6B 单层张量形状是 `512 × 1024`，按上面 4096×4096 测出的同一口径折算，每层融合约省 **21 µs**；28 层理论上限 **≈0.59 ms**。实测均值 0.53 ms 是上限的 90%，两者吻合。而这个上限本身只占端到端的 **0.77%** —— 所以 +0.70% 已经是这条路径能拿到的几乎全部。

**Decode（TPOT）判为噪声**

| 运行 | 基线 (ms/token) | CUDA fused | 提升 |
| :--- | ---: | ---: | ---: |
| 1 | 25.963 | 26.160 | −0.75% |
| 2 | 26.429 | 25.874 | +2.15% |
| 3 | 27.154 | 25.904 | +4.82% |
| 4 | 26.261 | 26.313 | −0.20% |
| 5 | 25.915 | 26.002 | −0.34% |

符号不一致、跨度 5.6 个百分点，理论该有的 +2.3% 完全被抖动淹没 —— decode 每 token 25~26 ms 里 Python 调度与逐 token 同步的开销就在同一量级，**这个量级的差异在本实验里不可测**。如实报告为噪声，而不是挑一次好看的写上去。

原始日志：[docs/e2e_qwen3_0.6b.log](docs/e2e_qwen3_0.6b.log)、[docs/e2e_qwen3_0.6b_repeat.log](docs/e2e_qwen3_0.6b_repeat.log)。

## 正确性覆盖

12 组用例全绿（[docs/pytest_sm120.log](docs/pytest_sm120.log)，`12 passed in 30.67s`），专门覆盖容易翻车的形状：

| 形状 | 覆盖的问题 |
| :--- | :--- |
| `H = 8191`（非 4 的倍数） | 走标量回退路径，验证 `float4` 分支的守卫 |
| `H = 128 < BLOCK=256` | 整段 warp 空转，验证 `-INFINITY` 参与运算不产生 NaN |
| `H = 8192`（= 32 × BLOCK） | 主路径，满占用 |
| `129 × 257 × 63` | SGEMM 的 M/N/K 均非 128 倍数，验证边界分支 |
| `1000 × 1000 × 1000` | 非 2 的幂 + 中等规模 |

## 快速开始

```bash
pip install -r requirements.txt

# 1) 纯编译检查（不需要 GPU，仅有 CUDA toolkit 即可）
bash scripts/compile_check.sh sm_120

# 2) 正确性（需要 GPU）
python -m pytest tests/test_correctness.py -v

# 3) 基准（首次运行会在线编译扩展，约 1~2 分钟）
export TORCH_CUDA_ARCH_LIST=12.0                  # 5060 Ti；4090 用 8.9，A100 用 8.0，T4 用 7.5
python benchmarks/bench.py --op all --peak-bw 448 --peak-tflops 23

# 4) 端到端（需单独装 transformers==4.51.3，见 requirements.txt）
python benchmarks/bench_e2e.py --model Qwen/Qwen3-0.6B --prompt-length 512 --decode-steps 64
```

`--peak-bw / --peak-tflops` 是唯一需要按卡改的参数；内置型号表里没有的卡会 fallback 到 1000 GB/s / 30 TFLOPS，必须显式覆盖，否则表里的百分比没有意义（也不会被 README 引用）。

## 目录结构

```
csrc/
  common.cuh     # warp shuffle / block 两级归约、CUDA 错误检查
  ops.h          # 9 个 launcher 声明（.cu 与 pybind11 之间的唯一契约）
  rmsnorm.cu     # naive(3 kernel) / fused(12B) / fused+res(16B)
  softmax.cu     # naive(3 kernel) / fused(smem) / online(running max)
  sgemm.cu       # naive / 32x32 tiling / 128x128+8x8 register tiling
  bindings.cpp   # pybind11 绑定：Tensor -> 裸指针，参数校验
python/miniops/  # 包名故意不叫 kernels：会顶掉 HuggingFace 的 kernels 包
  cuda_ops.py    # torch.utils.cpp_extension 在线编译 + variant 分发
  triton_ops.py  # Triton 实现（与手写 CUDA 同口径对比）
  reference.py   # torch 参考实现 + 误差检查
benchmarks/bench.py        # CUDA Event 计时、带宽/TFLOPS、markdown 输出
benchmarks/bench_e2e.py    # Qwen3 接入与 prefill/decode 端到端对比
tests/test_correctness.py  # 12 组用例
scripts/compile_check.sh   # nvcc -c + -Xptxas -v，无 GPU 也能查寄存器/spill
docs/                      # 原始日志：bench / compile / pytest / e2e
```

设计约束：**`.cu` 不 include torch**，`ops.h` 只暴露裸指针 + `cudaStream_t`。因此 kernel 层可以在无 GPU、无 PyTorch 的机器上独立编译验证（`docs/compile_sm120.log` 就是纯 `nvcc -c` 的产物）。

## 12 B 还是 16 B

`rmsnorm` 的访存口径是面试最容易被追问的点，两个版本都实装：

| 版本 | 读写构成 | B/元素 |
| :--- | :--- | ---: |
| `rmsnorm_fused` | 读 x + 读 residual + 写 y | 12 |
| `rmsnorm_fused_residual` | 上述三项 + 写回 `x + residual` | 16 |

真实 LLM（Llama / Qwen）里，下一层残差连接要用到更新后的 residual stream，所以量产实现是 **16 B** —— 这也是 `bench_e2e.py` 里接进 Qwen3 的那个版本，端到端代价里已经含这笔写回。

torch 那一行不填访存：`z=x+r` → `pow` → `mean` → `rsqrt` → `mul` 是多次 kernel 往返，没有单一理论字节数，硬折算一个值只会造成口径混用。

## 已知限制

- **只支持 fp32**：真实推理用 bf16/fp16，本仓库没有做半精度路径；端到端实验因此也只是"fp32 下单个融合点的收益"，不是生产推理成绩
- **只有一个融合点**：Attention、MLP 内部未融合，结论 3 的 Amdahl 上限就是由此而来
- **未运行 ncu**：无 performance counter 权限，瓶颈判断基于理论访存推算 + 有效带宽交叉验证，不是实测 counter
- **峰值常数是估计值**：所以不报"占峰值 %"，只报倍率与有效带宽
- **decode 端到端不可测**：噪声跨度（5.6 个百分点）大于信号（2.3 个百分点），如实标注为噪声
- **`transformers==4.51.3` 是硬依赖**：4.52+ 的 decoder layer 改为返回 tensor / `Cache` 对象，`bench_e2e.py` 按 4.51 的 `tuple` + `past_key_values` 接口写，升级即挂
- `softmax` 的标量路径仍在（`H % 4 != 0`），正确性优先
- `softmax` 仍是两次 block 级归约，`H ≤ 1024` 时的纯 warp 归约尚未实现
- `sgemm` 的 `tiled` 未优化，作为负收益对照保留

## 调试记录：三类典型缺陷

按发现阶段排列，这三类恰好覆盖了 CUDA 工程中最常见的坑：

| 阶段 | 缺陷 | 症状 |
| :--- | :--- | :--- |
| 编译期 | 预处理指令拼写、`reinterpret_cast` 目标类型错误、模板实参缺失 | 直接报错，最容易被发现 |
| 链接期 | `.cu` 里 launcher 定义在 `namespace mini`，头文件却声明在全局 | 编译通过、`import` 时 `undefined symbol: _Z16...`（全局符号）而非 `_ZN4mini16...` |
| 运行期 | 行宽小于 block 时，空 warp 的 `m = -INFINITY` 让 `exp(m - M)` 算出 `inf - inf` | 整行输出 NaN，且只在 `H < BLOCK` 的形状上复现 |

第三类的判据值得记下来：凡是 `for (i = threadIdx.x; i < N; i += BLOCK)` 后面跟归约的 kernel，都要问一句"N < BLOCK 时，没进循环的线程其初值参与运算会发生什么"。

还有两个不算缺陷但值得记的坑：

- **`torch.utils.cpp_extension` 的 JIT 编译**：`TORCH_CUDA_ARCH_LIST` 不设会编到错误的 SM，跑起来是 `no kernel image is available`。
- **包名冲突**：本项目原先叫 `python/kernels`，`sys.path` 一插入就顶掉了 HuggingFace Transformer 的 `kernels` 包，`from kernels import CUDAProperties` 直接失败。改成 `miniops` 是根治，靠 `importlib` 按路径加载只是绕。

## 后续方向

1. **Attention kernel**（FlashAttention 式的 online softmax + 融合 residual/norm）：这是唯一能把端到端收益从 0.7% 拉上去的方向
2. Decode 阶段 GEMV / 小 batch GEMM（访存受限，与 SGEMM 完全不同的优化套路）
3. bf16 / fp16 路径，以及 `wmma` / MMA 手写 Tensor Core GEMM —— 补上结论 2 里纯 CUDA Core 与 TF32 之间的差距
4. Softmax 单次归约（`H ≤ 1024` 时纯 warp 归约，免掉两次 `__syncthreads()`）
5. 修 `tiled` 的算术强度问题，或改为 K 维展开 + `cp.async`
