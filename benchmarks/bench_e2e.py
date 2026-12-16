"""把 fused Add+RMSNorm 接入真实 Qwen3，比较 prefill/decode 的端到端收益。

示例：
  python benchmarks/bench_e2e.py --model Qwen/Qwen3-0.6B

只替换每层 attention 后的 residual add + post_attention_layernorm；
input_layernorm、attention、MLP 仍使用 Hugging Face 原实现。
当前 CUDA kernel 只支持 fp32，因此模型也以 fp32 加载。
"""

import argparse
import inspect
import statistics
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from miniops import cuda_ops  # noqa: E402


def _call_attention(layer, hidden_states, *, attention_mask, position_ids,
                    past_key_values, output_attentions, use_cache,
                    cache_position, position_embeddings, extra):
    """兼容 transformers 不同版本中 attention 的参数名差异。"""
    fn = layer.self_attn.forward
    params = inspect.signature(fn).parameters
    has_var_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())

    candidates = {
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "output_attentions": output_attentions,
        "use_cache": use_cache,
        "cache_position": cache_position,
        "position_embeddings": position_embeddings,
    }
    if "past_key_values" in params:
        candidates["past_key_values"] = past_key_values
    else:
        candidates["past_key_value"] = past_key_values

    if "position_embeddings" in params:
        p = params["position_embeddings"]
        if position_embeddings is None and p.default is p.empty:
            raise RuntimeError("当前 transformers 版本要求 position_embeddings，但上游未传入")

    kwargs = {k: v for k, v in candidates.items() if k in params}
    for key, value in extra.items():
        if key in params or has_var_kwargs:
            kwargs[key] = value
    return layer.self_attn(hidden_states, **kwargs)


def fused_decoder_forward(layer, hidden_states, attention_mask=None,
                          position_ids=None, past_key_value=None,
                          output_attentions=False, use_cache=False,
                          cache_position=None, position_embeddings=None,
                          past_key_values=None, **kwargs):
    """等价于 HF decoder layer，但融合 attention 后的 add + RMSNorm。"""
    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    past = past_key_values if past_key_values is not None else past_key_value

    attn_outputs = _call_attention(
        layer,
        normed,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        extra=kwargs,
    )
    attn_output = attn_outputs[0]

    post_norm = layer.post_attention_layernorm
    eps = getattr(post_norm, "eps", getattr(post_norm, "variance_epsilon", 1e-6))
    shape = residual.shape
    hidden = shape[-1]
    # kernel 接收 [rows, hidden]，故把 [batch, seq, hidden] 展平后调用。
    residual_2d = residual.contiguous().view(-1, hidden)
    attn_2d = attn_output.contiguous().view(-1, hidden)
    normed_2d, new_residual_2d = cuda_ops.rmsnorm_residual(
        residual_2d, attn_2d, post_norm.weight, eps=eps
    )
    normed = normed_2d.view(shape)
    new_residual = new_residual_2d.view(shape)

    output = new_residual + layer.mlp(normed)
    outputs = (output,)
    if output_attentions:
        outputs += (attn_outputs[1] if len(attn_outputs) > 1 else None,)
    # 老版本 attention 会把 present_key_value 作为第三项返回。
    if use_cache and len(attn_outputs) > 2:
        outputs += (attn_outputs[2],)
    return outputs


def patch_qwen3(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError("未找到 model.model.layers；该脚本目前面向 Qwen3ForCausalLM")
    for layer in layers:
        if hasattr(layer, "_mini_original_forward"):
            continue
        layer._mini_original_forward = layer.forward
        layer.forward = types.MethodType(fused_decoder_forward, layer)
    return len(layers)


@torch.inference_mode()
def prefill_once(model, input_ids):
    return model(input_ids=input_ids, use_cache=False).logits


@torch.inference_mode()
def decode_once(model, input_ids, steps):
    # KV cache 的 prefill 不计时，只测逐 token decode。
    first = model(input_ids=input_ids, use_cache=True)
    past = first.past_key_values
    next_token = first.logits[:, -1:].argmax(dim=-1)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        out = model(input_ids=next_token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_token = out.logits[:, -1:].argmax(dim=-1)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def measure(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), min(samples), max(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B",
                        help="Hugging Face 模型名或本地目录")
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--attn-implementation", default="sdpa",
                        choices=["sdpa", "eager"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA GPU")
    if args.prompt_length < 1 or args.decode_steps < 1:
        raise ValueError("prompt-length 和 decode-steps 必须为正数")

    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"# device: {torch.cuda.get_device_name(0)}")
    print(f"# model: {args.model} | dtype: fp32 | attention: {args.attn_implementation}")

    load_kwargs = dict(attn_implementation=args.attn_implementation)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, **load_kwargs
        )
    except TypeError:  # 兼容旧版 transformers
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32, **load_kwargs
        )
    model = model.cuda().eval()

    input_ids = torch.randint(
        0, model.config.vocab_size,
        (args.batch_size, args.prompt_length), device="cuda"
    )
    baseline_logits = prefill_once(model, input_ids)

    baseline_prefill = measure(
        lambda: prefill_once(model, input_ids), args.warmup, args.repeats
    )
    baseline_decode = measure(
        lambda: decode_once(model, input_ids, args.decode_steps),
        max(1, args.warmup - 1), max(2, args.repeats - 2),
    )

    count = patch_qwen3(model)
    print(f"# patched layers: {count}（每层仅替换 attention 后的 add + RMSNorm）")
    fused_logits = prefill_once(model, input_ids)
    max_diff = (baseline_logits - fused_logits).abs().max().item()
    torch.testing.assert_close(fused_logits, baseline_logits, rtol=1e-3, atol=1e-3)
    print(f"# prefill logits max_abs_diff: {max_diff:.3e}")

    fused_prefill = measure(
        lambda: prefill_once(model, input_ids), args.warmup, args.repeats
    )
    fused_decode = measure(
        lambda: decode_once(model, input_ids, args.decode_steps),
        max(1, args.warmup - 1), max(2, args.repeats - 2),
    )

    def row(name, base, fused, unit, higher_is_better=False):
        ratio = fused / base if higher_is_better else base / fused
        return (name, f"{base:.3f} {unit}", f"{fused:.3f} {unit}",
                f"{(ratio - 1) * 100:+.2f}%")

    rows = [
        row("Prefill 时延", baseline_prefill[0] * 1000, fused_prefill[0] * 1000, "ms"),
        row("Decode TPOT", baseline_decode[0] * 1000 / args.decode_steps,
            fused_decode[0] * 1000 / args.decode_steps, "ms/token"),
        row("Decode 吞吐", args.decode_steps / baseline_decode[0],
            args.decode_steps / fused_decode[0], "token/s", higher_is_better=True),
    ]
    print("\n| 指标 | HF 基线 | CUDA fused | 提升 |")
    print("| :--- | ---: | ---: | ---: |")
    for values in rows:
        print("| " + " | ".join(values) + " |")
    print("\n计时口径：同一进程、同一输入，预热后取中位数；包含 Python 调度与采样 argmax。")
    print(f"Prefill min/max: {baseline_prefill[1]*1000:.2f}/{baseline_prefill[2]*1000:.2f} ms"
          f" -> {fused_prefill[1]*1000:.2f}/{fused_prefill[2]*1000:.2f} ms")


if __name__ == "__main__":
    main()
