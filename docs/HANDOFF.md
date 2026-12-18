# 项目交接与决策记录（HANDOFF）

本文件记录 v1.0 封版时的**环境事实、实测数据、踩坑清单、被推翻的结论、遗留问题**。

README 用来对外讲结论，本文件用来对内还原过程 —— 包括哪些说法曾经是错的、为什么错。

---

## 1. 硬件与环境（复现必须的参数）

| 项 | 值 |
| :--- | :--- |
| GPU | NVIDIA RTX 5060 Ti 16 GB，sm_120，计算能力 (12, 0) |
| CUDA | 12.8（V12.8.93） |
| torch | 2.10.0+cu128 |
| Python | 3.12.13 |
| 必须设置 | `TORCH_CUDA_ARCH_LIST=12.0` |
| 必须传入 | `--peak-bw 448 --peak-tflops 23` |
| transformers | **必须 `==4.51.3`** |

两个硬约束：

1. `bench.py` 内置的峰值型号表里**没有 5060 Ti**。不显式传参会 fallback 到 1000 GB/s / 30 TFLOPS，算出超过 100% 的荒谬值。
2. `transformers>=4.51` 会解析到 4.57.6 并直接崩溃；4.57.6 与 5.27.1 均不可用，见 §4 坑 6。

---

## 2. 架构约束

分层单向依赖：

```
bench / tests → cuda_ops（torch.utils.cpp_extension.load）→ bindings.cpp → ops.h → .cu + common.cuh
```

- `ops.h` 只暴露裸指针 + `cudaStream_t`，是 `.cu` 与 pybind11 之间唯一契约
- `.cu` 不 include torch，因此 kernel 层可在无 GPU、无 PyTorch 的机器上 `nvcc -c` 独立验证（`docs/compile_sm120.log` 即为此产物）
- Python 包名是 `miniops`，**不能叫 `kernels`**，原因见 §4 坑 4

---

## 3. 实测数据

原始日志：`docs/bench_result.txt`、`docs/bench_result_5070ti_laptop.txt`（上一代卡，仅跨卡对照）、`docs/compile_sm120.log`、`docs/pytest_sm120.log`、`docs/e2e_qwen3_0.6b.log`、`docs/e2e_qwen3_0.6b_repeat.log`。

### 3.1 Fused Add + RMSNorm（rows=4096, hidden=4096, fp32）

| 版本 | 访存 (B/元素) | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: | ---: |
| torch (`add` + `rms_norm`) | — | 1.6694 | — | 1.00× |
| cuda naive（3 kernel） | 28 | 0.9763 | 481.1 | 1.71× |
| **cuda fused** | **12** | **0.5086** | 395.9 | **3.28×** |
| cuda fused+res | 16 | 0.7007 | 383.1 | 2.38× |
| triton | 12 | 0.5095 | 395.1 | 3.28× |
| triton+res | 16 | 0.7038 | 381.4 | 2.37× |

### 3.2 Softmax（rows=4096, hidden=4096, fp32）

| 版本 | 耗时 (ms) | 有效带宽 (GB/s) | 相对 torch |
| :--- | ---: | ---: | ---: |
| torch.softmax | 0.3444 | 389.7 | 1.00× |
| cuda naive（3 kernel） | 0.8618 | 155.7 | 0.40× |
| **cuda fused** | **0.3467** | 387.1 | **0.99×** |
| cuda online | 0.3517 | 381.6 | 0.98× |
| triton | 0.3476 | 386.2 | 0.99× |

向量化之后已追平 torch（99.3%）；上一代卡未向量化时慢 28%。

### 3.3 SGEMM（M=N=K=4096）

| 版本 | 耗时 (ms) | TFLOPS | 相对 cuBLAS fp32 | 相对 naive |
| :--- | ---: | ---: | ---: | ---: |
| cublas (fp32) | 8.6165 | 16.0 | 1.00× | 11.1× |
| **cublas (tf32)** | **5.5691** | **24.7** | **1.55×** | **17.1×** |
| cuda naive | 95.3040 | 1.4 | 0.09× | 1.00× |
| cuda tiled（32×32） | 110.2675 | 1.2 | 0.08× | 0.86×（慢 15.7%） |
| cuda reg（128×128, 8×8） | 21.8697 | 6.3 | 0.39× | 4.36× |
| triton（autotune） | 5.7115 | 24.1 | 1.51× | 16.7× |

关键比值：`5.5691 / 5.7115 = 97.5%` —— Triton 达到 cuBLAS **TF32** 的 97.5%。

### 3.4 寄存器 / smem（sm_120，全部 0 spill）

| kernel | 寄存器 | smem |
| :--- | ---: | ---: |
| rmsnorm fused scalar / vec4 | 40 / 40 | 128 B |
| rmsnorm normalize / sumsq / add | 40 / 39 / 12 | 128 B / 128 B / 0 |
| softmax fused / vec4 | 40 / 39 | 128 B |
| softmax online | 31 | 272 B |
| softmax row_max / row_exp_sum / row_div | 38 / 21 / 40 | 128 B |
| sgemm reg | 134 | 16384 B |
| sgemm tiled | 38 | 8448 B |
| sgemm naive | 37 | 0 |

跨卡对照（本地 sm_89）：rmsnorm vec4 是 44、sgemm reg 是 130。

### 3.5 端到端 Qwen3-0.6B

每层仅把 attention 后的 `add + post_attention_layernorm` 换成 CUDA `rmsnorm_residual`，共 28 层；`input_layernorm`、attention、MLP 保持 HF 原实现，fp32 加载。

- 正确性：prefill logits `max_abs_diff = 8.899e-05`
- Prefill 5 次运行均值：`76.81 → 76.28 ms`，省 **0.53 ms / +0.70%**（5 次里 4 次为正）
- Decode TPOT：`−0.75% / +2.15% / +4.82% / −0.20% / −0.34%`，符号不一致、跨度 5.6 个点 > 理论信号 2.3 个点，**判为噪声**

### 3.6 正确性

`12 passed in 30.67s`，覆盖 `H=8191`（非 4 倍数走标量回退）、`H=128 < BLOCK=256`（空 warp 的 `-INFINITY`）、`H=8192`、`129×257×63`（GEMM 边界）、`1000³`。

---

## 4. 踩坑清单

| # | 现象 | 根因 | 修法 |
| :--- | :--- | :--- | :--- |
| 1 | `#pragama once`、`reinterpret_cast` 目标类型错、模板实参缺失 | 编译期拼写 | 按报错逐个修 |
| 2 | `undefined symbol: _Z16sgemm_reg_launch...` | launcher 定义在 `namespace mini`，`ops.h` 声明在全局，符号名 `_Z16` vs `_ZN4mini16` 对不上 | 9 个声明包进 `namespace mini`，`bindings.cpp` 加 `using namespace mini;` |
| 3 | `softmax[1-128]` 输出整行 NaN | `H < BLOCK` 时空 warp 的 `m = -INFINITY`，`exp(-inf - (-inf))` 产生 NaN | 改成 `(m == -INFINITY) ? 0.f : l * __expf(m - M)`（两处） |
| 4 | `ImportError: cannot import name 'CUDAProperties' from 'kernels'` | 本项目 `python/kernels` 顶掉 HuggingFace 的 `kernels` 包；`sys.modules` 已被 transformers 占位，延迟插 `sys.path` 无效 | 临时用 `importlib.spec_from_file_location` 绕过；封版时改名 `python/miniops` 根治 |
| 5 | `sgemm/triton mismatch: max_abs_err=3.04e-01` | Triton `tl.dot` 走 TF32，K=4096 累加误差 O(1e-1)，期望≈0 的元素被 `atol=5e-2` 卡住 | 按变体设容差；补 `cublas (tf32)` 做公平对照 |
| 6 | `AttributeError: 'tuple' object has no attribute 'dtype'` | transformers 4.57.6 / 5.27.1 的 decoder layer 返回 tensor + `Cache`；脚本按 4.51 的 tuple + `past_key_values` 写 | `transformers==4.51.3`，写进 requirements 钉死 |
| 7 | HF 镜像 `HTTP 429 Rate limited` | 镜像限流 | 改用 ModelScope 下载到 `/data/hf/Qwen3-0.6B`，`--model` 传本地路径 |
| 8 | 提交时仓库里多出一个名叫 `1.5x` 的垃圾文件 | `git commit -m "…『1.5x』…"` 中的中文引号导致 PowerShell 截断参数 | 删文件，改用 here-string 经 stdin 传入（`$msg \| git commit -F -`） |

坑 3 的通用判据：**凡是 `for (i = threadIdx.x; i < N; i += BLOCK)` 后跟归约的 kernel，都要问一句"N < BLOCK 时，没进循环的线程其初值参与运算会发生什么"。**

---

## 5. 被封版时推翻的 5 处说法

这些是**主动纠错**，不是笔误。留档是为了避免下次又把同一批数字贴回去。

| 原说法 | 改成 | 原因 |
| :--- | :--- | :--- |
| 保留「占峰值 %」列 | 整列删掉，单开一节解释 | `naive` 算出 107.4%、`triton` 算出 104.7%，都超过理论峰值。名字义字节含了被 L2 命中的 `weight` 读（4096 float = 16 KB，4096 行反复命中）；`triton` 走的是 TF32 单元，和 fp32 峰值不是同一个硬件 |
| `tiled` 比 naive 慢 18% | 慢 **15.7%** | 18% 来自旧卡那次 naive=93.1617；本卡 naive 是 95.3040，`110.2675/95.3040 = 1.157` |
| 正确性表里列了 `4096×4096` 用例 | 换成 `H=8192`、`1000×1000×1000` | 测试文件里根本没有该用例，是照抄旧表带过来的不实项 |
| 把 `0.3724 ms` 写进 5060 Ti 的 softmax 表 | 删掉 | 0.3724 是 5070 Ti **未向量化**的数据，同表混两代卡 + 两个变量 |
| 「补上那 2.6 倍差距」 | 改成具体数字（cuBLAS fp32 16.0 vs TF32 24.7） | 2.6 这个倍数推不出来，属于估算的量级 |

另外 decode 从「提升 −0.75%」这类写法，改成明确的「判为噪声」，并写清判据：符号不一致 + 跨度 5.6 点 > 信号 2.3 点。

---

## 6. 遗留问题

### 6.1 README 里「21 µs」的推导链不够干净（唯一实质遗留）

README「Amdahl 对账」一段写：每层约省 **21 µs**，28 层上限 ≈0.59 ms，实测 0.53 ms 是上限的 90%。

问题：按 `(1.6694 − 0.7007) / 32 = 30.3 µs` 折算，单层应省 30 µs 而非 21 µs。21 是用结果倒推凑出来的，别人拿 1.6694 自己除一下就会发现对不上。

建议替换为从字节推的版本：

- 单层 512×1024 = 0.52 M 元素；`fused+res` 16 B/元素需搬 8.4 MB，按实测 383 GB/s ≈ **22 µs**
- baseline 的 `add` + `rms_norm` 理论最少 28 B/元素 → 14.7 MB ≈ **38 µs**
- 单层差 ≈ **16 µs**，28 层 ≈ **0.45 ms**，与实测 0.53 ms 同量级（实测略高，因为 torch fp32 的实际趟数多于理论最小 28 B）
- 严格上限：把这块**完全消掉**最多省 `38 µs × 28 ≈ 1.06 ms`，即 prefill 的 1.4%，实测拿到了其中约一半

这样每步都能自行验算，不依赖倒推。

### 6.2 其他

- **未运行 ncu**：无 performance counter 权限，瓶颈判断基于理论访存推算 + 有效带宽交叉验证，不是实测 counter
- **只支持 fp32**：无 bf16/fp16 路径，端到端实验因此只是「fp32 下单个融合点的收益」
- **只有一个融合点**：Attention / MLP 内部未融合，这既是 Amdahl 上限的来源，也是下一步的方向
- **`softmax` 仍是两次 block 级归约**：`H ≤ 1024` 的纯 warp 归约未实现
- **`sgemm` 的 `tiled` 未优化**：作为负收益对照有意保留

---

## 7. 后续方向

1. **Attention kernel**（FlashAttention 式 online softmax + 融合 residual/norm）—— 唯一能把端到端收益从 0.7% 拉上去的方向
2. Decode 阶段 GEMV / 小 batch GEMM（访存受限，与 SGEMM 完全不同的套路）
3. bf16 / fp16 路径 + `wmma` / MMA 手写 Tensor Core GEMM
4. Softmax 单次归约（`H ≤ 1024` 纯 warp 归约，省两次 `__syncthreads()`）
5. 修 `tiled` 的算术强度问题，或改 K 维展开 + `cp.async`

---

## 8. 常用命令

```bash
# 编译检查（不需要 GPU）
bash scripts/compile_check.sh sm_120

# 正确性
python -m pytest tests/test_correctness.py -v

# 单算子 benchmark
export TORCH_CUDA_ARCH_LIST=12.0
python benchmarks/bench.py --op all --peak-bw 448 --peak-tflops 23

# 端到端
python benchmarks/bench_e2e.py --model /data/hf/Qwen3-0.6B --prompt-length 512 --decode-steps 64
```
