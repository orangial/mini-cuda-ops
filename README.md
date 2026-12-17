# mini-cuda-ops

面向 LLM 推理的三类基础算子（**Add+RMSNorm**、**Softmax**、**SGEMM**）的 CUDA 实现，包含从 naive 到优化的多级版本，提供同口径的 PyTorch / Triton 对比、边界用例测试、CUDA Event 计时以及 Qwen3-0.6B 端到端接入脚本。

## 测试环境

| 项目 | 配置 |
| :--- | :--- |
| GPU | NVIDIA RTX 5060 Ti 16 GB (`sm_120`) |
| CUDA | 12.8 (`V12.8.93`) |
| Python / PyTorch | 3.12.13 / 2.10.0+cu128 |
| 数据类型 | `fp32` |
| 参考峰值参数 | 448 GB/s、23 TFLOPS（`--peak-bw 448 --peak-tflops 23`） |

原始 benchmark 输出见 [docs/bench_result.txt](docs/bench_result.txt)。

---

## 基准测试与归因分析

### 1. Fused Add + RMSNorm（`rows=4096, hidden=4096`）

| 版本 | 理论访存 (B/元素) | 耗时 (ms) | 有效带宽 (GB/s) | 相对 PyTorch |
| :--- | ---: | ---: | ---: | ---: |
| torch (`add` + `rms_norm`) | — | 1.6694 | — | 1.00× |
| cuda naive（3 kernel） | 28 | 0.9763 | 481.1 | 1.71× |
| **cuda fused** | **12** | **0.5086** | 395.9 | **3.28×** |
| cuda fused+res | 16 | 0.7007 | 383.1 | 2.38× |
| triton | 12 | 0.5095 | 395.1 | 3.28× |
| triton+res | 16 | 0.7038 | 381.4 | 2.37× |

* **结果**：`cuda fused` 耗时 0.5086 ms（相对 PyTorch 3.28×、相对 naive 0.52×，与 Triton 基本持平）；`cuda naive` 名义有效带宽 481.1 GB/s 高于 `fused` 的 395.9 GB/s，且超出 448 GB/s 的 HBM 理论峰值。
* **原因**：
  * **融合收益来自访存量下降**：`fused` 将单元素访存从 28 B 降至 12 B（降幅 57%），耗时降至 52%。单 kernel 内同时执行归约与归一化导致 L2 复用率略低于三个独立流式 kernel，有效带宽略有回落（395.9 vs 约 412 GB/s），但总访存字节数减少幅度远大于带宽利用率损失。
  * **naive 超出理论带宽的口径说明**：28 B/元素的名义口径包含 `weight` 读（4096 个 float = 16 KB），该向量被 4096 行重复读取并全程命中 L2，未产生实际 HBM 流量。扣除 `weight` 按 24 B/元素折算，真实 HBM 带宽约为 412 GB/s（约占峰值 92%）。
  * **12 B 与 16 B 版本差异**：`rmsnorm_fused` 仅读 `x`、读 `residual`、写 `y`（12 B/元素）；`rmsnorm_fused_residual` 额外写回 `x + residual` 供下游残差流复用（16 B/元素）。Qwen3 端到端脚本接入的是 16 B 版本。PyTorch 原生路径为 `add -> pow -> mean -> rsqrt -> mul` 多 kernel 往返，无单一理论字节数，故不填访存列。

---

### 2. Softmax（`rows=4096, hidden=4096`）

| 版本 | 耗时 (ms) | 有效带宽 (GB/s) | 相对 PyTorch | 寄存器 / smem |
| :--- | ---: | ---: | ---: | :--- |
| torch.softmax | 0.3444 | 389.7 | 1.00× | — |
| cuda naive（3 kernel） | 0.8618 | 155.7 | 0.40× | — |
| **cuda fused (`float4`)** | **0.3467** | 387.1 | **0.99×** | 39 regs / 0 spill |
| cuda online | 0.3517 | 381.6 | 0.98× | 31 regs / 272 B smem |
| triton | 0.3476 | 386.2 | 0.99× | — |

* **结果**：`cuda fused` 达到 0.3467 ms，相对 naive 加速 2.49×，与 `torch.softmax`（0.3444 ms）及 Triton（0.3476 ms）差距在 1% 以内；`cuda online` 耗时 0.3517 ms，略慢于 `fused`。
* **原因**：
  * **融合 + 向量化访存共同起效**：`naive` 需落盘中间矩阵 `e`，产生 3 趟 HBM 读写；`fused` 将访存压缩为 1 趟，并在 `H % 4 == 0` 时启用 `float4` 向量化（否则回退标量），将单次访存指令宽度从 4 B 提升至 16 B，编译产物 SASS 中生成 `LDG.E.128` / `STG.E.128`，寄存器占用 39 个且无 spill。仅做融合不做向量化时，无法追平 PyTorch。
  * **online 版本略慢的开销来源**：`online` 通过 running max 维护单趟归约，但迭代中额外的 `exp` 重标定计算抵消了少写一次中间结果的收益；保留该版本用于作为 Attention 场景（无法预知整行最大值）的标准实现形态。

---

### 3. SGEMM（`M=N=K=4096`）

| 版本 | 耗时 (ms) | TFLOPS | 相对 cuBLAS fp32 | 相对 naive |
| :--- | ---: | ---: | ---: | ---: |
| cublas (fp32) | 8.6165 | 16.0 | 1.00× | 11.1× |
| **cublas (tf32)** | **5.5691** | **24.7** | **1.55×** | **17.1×** |
| cuda naive | 95.3040 | 1.4 | 0.09× | 1.00× |
| cuda tiled（32×32） | 110.2675 | 1.2 | 0.08× | 0.86× |
| cuda reg（128×128, 8×8） | 21.8697 | 6.3 | 0.39× | 4.36× |
| triton（autotune） | 5.7115 | 24.1 | 1.51× | 16.7× |

手写版本微架构指标对比：

| 版本 | 每线程输出数 | 每次 smem 读对应 FMA | 寄存器 | smem | 耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| naive | 1 | 0（直读 global） | 37 | 0 | 95.3040 |
| tiled（32×32） | 4 | 2 | 38 | 8448 B | 110.2675 |
| reg（128×128, 8×8） | 64 | 8 | 134 | 16384 B | 21.8697 |

* **结果**：`cuda tiled`（110.27 ms）出现负优化，慢于 `naive`（95.30 ms）；`cuda reg` 达到 6.3 TFLOPS（naive 的 4.36×、cuBLAS fp32 的 39.4%）；Triton `autotune` 达到 24.1 TFLOPS（cuBLAS TF32 的 97.5%），数值上超过 23 TFLOPS 的 fp32 估计峰值。
* **原因**：
  * **`tiled` 负优化**：32×32 分块配 256 线程，每线程仅负责 4 个输出元素，K 维每轮需读 2 次 smem 换取 4 次 FMA，算术强度未有效提升，瓶颈从 global 访存平移至 smem 带宽与同步开销。
  * **`reg` 加速与占用率权衡**：128×128 块内每线程计算 8×8=64 个输出，smem 复用比从 2 提升至 8；代价是单线程使用 134 个寄存器，导致每 SM 仅驻留 1 个 block（占用率约 25%），但避免了寄存器 spill 到 local memory 的更大开销。
  * **与 Triton / cuBLAS TF32 的硬件单元差异**：`cuda reg` 与 `cublas (fp32)` 均运行在 CUDA Core 上（cuBLAS fp32 上限为 16.0 TFLOPS）；Triton 的 `tl.dot` 对 fp32 输入默认启用 TF32 Tensor Core（上限 24.7 TFLOPS），两者计算硬件不同，不能直接用 fp32 峰值计算利用率。在 CUDA Core 路径上继续微调分块参数无法跨越该硬件差距，需切换至半精度 + `wmma` / MMA 指令。

---

### 4. 端到端评测：Qwen3-0.6B（Prefill / Decode）

`benchmarks/bench_e2e.py` 通过 `types.MethodType` 替换 Qwen3-0.6B 共 28 层 DecoderLayer 的 `forward`，仅将每层 attention 后的 `residual add + post_attention_layernorm` 替换为 `cuda_ops.rmsnorm_residual`（16 B 版本）；`input_layernorm`、attention、MLP 保持 HF 原实现，模型以 `fp32` 加载。

* **精度验证**：Prefill 输出 `logits` 的 `max_abs_diff = 8.899e-05`（通过 `rtol=1e-3, atol=1e-3` 校验）。

**Prefill（`prompt_length=512`, `batch_size=1`，1 次单跑 + 4 次重复共 5 次独立运行）**

| 运行轮次 | HF 基线 (ms) | CUDA fused (ms) | 相对提升 | 绝对节省 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 76.629 | 76.058 | +0.75% | +0.57 |
| 2 | 76.745 | 76.128 | +0.81% | +0.62 |
| 3 | 76.827 | 76.186 | +0.84% | +0.64 |
| 4 | 76.659 | 76.862 | −0.27% | −0.20 |
| 5 | 77.207 | 76.177 | +1.35% | +1.03 |
| **均值** | **76.81** | **76.28** | **+0.70%** | **+0.53** |

* **结果**：Prefill 均值耗时从 76.81 ms 降至 76.28 ms，节省 0.53 ms（+0.70%）。
* **原因**：受 Amdahl 定律约束。Qwen3-0.6B 单层张量形状为 `512 × 1024`，按同口径微基准折算，单层融合节省约 21 µs，28 层理论上限为 `28 × 21 µs ≈ 0.59 ms`，仅占 76.81 ms 总耗时的 **0.77%**。实测 0.53 ms 已达到该融合点理论上限的约 90%。进一步提升端到端性能需要扩大融合范围（Attention / MLP 内部）。

**Decode（TPOT，`decode_steps=64`）**

| 运行轮次 | HF 基线 (ms/token) | CUDA fused (ms/token) | 相对变化 |
| :--- | ---: | ---: | ---: |
| 1 | 25.963 | 26.160 | −0.75% |
| 2 | 26.429 | 25.874 | +2.15% |
| 3 | 27.154 | 25.904 | +4.82% |
| 4 | 26.261 | 26.313 | −0.20% |
| 5 | 25.915 | 26.002 | −0.34% |

* **结果**：5 次运行正负号不一致，波动跨度达 5.6 个百分点，判定为噪声。
* **原因**：理论收益约 +2.3%，但单步 decode 25~26 ms 中包含大量 Python 调度、HF 动态路由及逐 token 同步开销，其随机抖动幅值大于单点融合带来的信号量级，在当前评测口径下不可测。

原始日志：[docs/e2e_qwen3_0.6b.log](docs/e2e_qwen3_0.6b.log)、[docs/e2e_qwen3_0.6b_repeat.log](docs/e2e_qwen3_0.6b_repeat.log)。

---

## 正确性测试覆盖

`pytest` 共 12 组用例全部通过（[docs/pytest_sm120.log](docs/pytest_sm120.log)，`12 passed in 30.67s`），覆盖以下边界形状：

| 测试形状 | 验证目标 |
| :--- | :--- |
| `H = 8191` | 非 4 的倍数，触发 `float4` 向量化守卫并回退标量路径 |
| `H = 128`（`< BLOCK=256`） | 空转 warp 场景，验证 `-INFINITY` 初值参与归约不产生 NaN |
| `H = 8192`（`= 32 × BLOCK`） | 满占用主路径 |
| `129 × 257 × 63` | SGEMM 的 M/N/K 均非 128 倍数，验证分块边界判断 |
| `1000 × 1000 × 1000` | 非 2 的幂次中等规模矩阵 |

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 纯编译检查（仅需 CUDA Toolkit，无需 GPU；输出寄存器与 spill 信息）
bash scripts/compile_check.sh sm_120

# 2. 正确性测试（需要 GPU）
python -m pytest tests/test_correctness.py -v

# 3. 算子微基准测试（首次运行会触发 JIT 编译，约 1~2 分钟）
export TORCH_CUDA_ARCH_LIST=12.0   # RTX 5060 Ti；4090=8.9，A100=8.0，T4=7.5
python benchmarks/bench.py --op all --peak-bw 448 --peak-tflops 23

# 4. 端到端测试（需安装 transformers==4.51.3）
python benchmarks/bench_e2e.py --model Qwen/Qwen3-0.6B --prompt-length 512 --decode-steps 64
```

注：内置型号表未收录的 GPU 会默认回退至 `1000 GB/s / 30 TFLOPS`，运行 `bench.py` 时需通过 `--peak-bw` 和 `--peak-tflops` 显式指定目标硬件参数。

---

## 目录结构

```text
csrc/
  common.cuh                # warp shuffle / block 两级归约、CUDA 错误检查宏
  ops.h                     # 9 个算子 launcher 声明（.cu 与 pybind11 的唯一接口）
  rmsnorm.cu                # naive (3 kernel) / fused (12B) / fused+res (16B)
  softmax.cu                # naive (3 kernel) / fused (smem+float4) / online
  sgemm.cu                  # naive / 32x32 tiled / 128x128+8x8 register tiling
  bindings.cpp              # pybind11 绑定：Tensor 校验与裸指针提取
python/miniops/             # 避开 kernels 命名，防止遮蔽 HuggingFace kernels 包
  cuda_ops.py               # torch.utils.cpp_extension 在线编译与变体分发
  triton_ops.py             # Triton 对照实现
  reference.py              # PyTorch 参考实现与数值误差校验
benchmarks/
  bench.py                  # CUDA Event 计时、有效带宽/TFLOPS 统计与表格输出
  bench_e2e.py              # Qwen3-0.6B monkey patch 接入与 prefill/decode 评测
tests/
  test_correctness.py       # 12 组边界与数值精度用例
scripts/
  compile_check.sh          # nvcc -c -Xptxas -v 独立编译检查
docs/                       # 原始日志：bench / compile / pytest / e2e
```

**解耦约束**：所有 `.cu` 文件不依赖 `torch` 头文件，`ops.h` 仅暴露裸指针与 `cudaStream_t`。kernel 层可在无 GPU、无 PyTorch 的环境中通过 `nvcc -c` 独立编译验证（见 [docs/compile_sm120.log](docs/compile_sm120.log)）。

---

## 已知限制

* **精度限制**：仅实现 `fp32` 路径，未支持 `fp16` / `bf16`；端到端评测反映的是 fp32 下单融合点的收益，不代表生产级半精度推理性能。
* **融合范围**：仅替换每层 attention 后的 `add + post_attention_layernorm`，Attention 与 MLP 内部仍为 HF 原生实现。
* **性能剖析**：受环境 performance counter 权限限制未运行 `ncu`，瓶颈归因基于理论访存量、PTX/SASS 寄存器报告与有效带宽交叉验证。
* **峰值口径**：硬件峰值参数为估计值，因此主表仅报告绝对耗时、有效带宽与相对倍率，不报告峰值百分比。
* **依赖版本**：`bench_e2e.py` 强依赖 `transformers==4.51.3`（4.52+ 变更了 DecoderLayer 返回值类型与 `Cache` 接口）。
* **算子未尽优化**：`softmax` 在 `H % 4 != 0` 时走标量路径，且仍采用两次 block 级归约（未针对 `H <= 1024` 实现纯 warp 归约）；`sgemm` 的 `tiled` 版本保留为负收益对照。

---

## 调试与工程踩坑记录

| 阶段 | 问题现象 | 根因与修复 |
| :--- | :--- | :--- |
| 编译期 | 编译直接报错 | 预处理指令拼写、`reinterpret_cast` 类型不匹配、模板实参缺失，通过 `compile_check.sh` 静态拦截。 |
| 链接期 | 编译通过，`import` 时报错 `undefined symbol: _Z16...` | `.cu` 中 launcher 定义在 `namespace mini` 内，但 `ops.h` 声明在全局命名空间，导致 C++ 符号修饰（mangling）不一致。统一声明与定义命名空间后解决。 |
| 运行期 | 仅在 `H < BLOCK` 形状下整行输出 `NaN` | 未进入 `for (i = threadIdx.x; i < H; i += BLOCK)` 循环的空转线程持有初值 `m = -INFINITY`，归约求 `exp(m - M)` 时触发 `-inf - (-inf)`。为归约分支增加有效线程掩码/守卫。 |
| JIT 编译 | 运行时报错 `no kernel image is available` | 未设置 `TORCH_CUDA_ARCH_LIST`，导致 `cpp_extension` 编译到不匹配的 SM 架构。 |
| 导入冲突 | 加载 HF 模型时 `from kernels import CUDAProperties` 失败 | 本地目录原命名为 `python/kernels`，`sys.path.insert(0, ...)` 后遮蔽了 HuggingFace 依赖的 `kernels` 包。更名为 `miniops` 解决。 |

---

## 后续工作

1. **半精度与 Tensor Core**：补充 `fp16` / `bf16` 路径，基于 `wmma` / `mma` 实现 Tensor Core GEMM。
2. **扩大端到端融合面**：实现 FlashAttention 风格的 online softmax + attention kernel，并向 MLP（`SiLU+Mul`）扩展融合。
3. **Decode 阶段算子**：针对小 batch / `batch=1` 的访存受限场景，补充 GEMV 与小矩阵专用 kernel。
4. **Softmax 与 SGEMM 细化**：为 `H <= 1024` 的 Softmax 实现纯 warp 归约以省去 `__syncthreads()`；为 SGEMM 引入 K 维展开与 `cp.async` 异步拷贝。
