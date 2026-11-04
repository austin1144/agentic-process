"""Back-of-envelope serving math (Q21, Q25). Interviewers love candidates who can size things.

KV cache per token = 2 (K and V) x layers x kv_heads x head_dim x bytes_per_value
Weights           = params x bytes_per_param (fp16 = 2, int8 = 1, int4 = 0.5)
Concurrent seqs   = (GPU memory - weights - overhead) / (KV per token x avg context length)

Levers and their trade-offs:
- Continuous batching (vLLM, TGI, SGLang): fill GPU with many sequences; raises throughput a
  lot, slightly raises per-request latency.
- PagedAttention: KV cache in pages, no fragmentation, enables prefix sharing.
- Prefix caching: shared system prompt computed once; cuts TTFT and cost.
- Quantization: weights int8/int4 (AWQ, GPTQ) frees memory for more KV = more concurrency;
  KV-cache fp8 halves KV. Always re-run evals: quality loss is task dependent.
- GQA models (fewer kv_heads) are much cheaper to serve at long context.
- Speculative decoding: small draft model proposes tokens; cuts latency for memory-bound decode.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelShape:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int


SHAPES = {
    "llama-3.1-8b": ModelShape("llama-3.1-8b", 8.0, 32, 8, 128),
    "llama-3.1-70b": ModelShape("llama-3.1-70b", 70.0, 80, 8, 128),
    "mistral-7b": ModelShape("mistral-7b", 7.2, 32, 8, 128),
}


def kv_bytes_per_token(m: ModelShape, kv_bytes: float = 2) -> float:
    return 2 * m.layers * m.kv_heads * m.head_dim * kv_bytes


def plan(model: str = "llama-3.1-8b", gpu_gb: float = 80, weight_bytes: float = 2, kv_bytes: float = 2,
         avg_ctx: int = 4096, overhead_gb: float = 4) -> dict:
    m = SHAPES[model]
    weights_gb = m.params_b * 1e9 * weight_bytes / 1e9
    kv_tok = kv_bytes_per_token(m, kv_bytes)
    free_gb = gpu_gb - weights_gb - overhead_gb
    seqs = max(0, int(free_gb * 1e9 / (kv_tok * avg_ctx)))
    return {"model": model, "weights_gb": round(weights_gb, 1), "kv_mb_per_1k_tokens": round(kv_tok * 1000 / 1e6, 1),
            "free_for_kv_gb": round(free_gb, 1), "max_concurrent_seqs_at_ctx": seqs, "ctx": avg_ctx}


def chat_traffic(dau: int = 1_000_000, msgs_per_user: float = 8, in_tok: int = 1500, out_tok: int = 350,
                 peak_factor: float = 3.0) -> dict:
    """Q25 sizing: requests/sec and tokens/sec at peak."""
    per_day = dau * msgs_per_user
    avg_rps = per_day / 86_400
    peak_rps = avg_rps * peak_factor
    return {"requests_per_day": int(per_day), "avg_rps": round(avg_rps, 1), "peak_rps": round(peak_rps, 1),
            "peak_output_tok_per_s": int(peak_rps * out_tok), "peak_input_tok_per_s": int(peak_rps * in_tok),
            "daily_tokens_M": round(per_day * (in_tok + out_tok) / 1e6, 1)}


if __name__ == "__main__":
    for q in ("int16", "int8", "int4"):
        wb = {"int16": 2, "int8": 1, "int4": 0.5}[q]
        print(q, plan("llama-3.1-8b", gpu_gb=24, weight_bytes=wb))
    print(chat_traffic())
