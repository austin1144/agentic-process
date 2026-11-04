"""Week 3 / Lab 8 — Production ops.  Questions: Q21, Q22, Q23, Q24, Q25.  Runs offline.

    python -m labs.w3_08_ops
    uvicorn lab.serving.sse_app:app       # Q22, then use the curl in sse_app.py's docstring

Part A (Q24): register v1, ship v2 as a 10% canary, a guardrail detects a drop, auto-rollback.
Part B (Q21, Q25): capacity math. How many concurrent 4K-token chats fit on one GPU for an 8B model
at fp16 / int8 / int4? How many requests/sec does "1M daily users" really mean?
Part C (Q23): replay the trace file written by Lab 4 and compute cost/latency per span type.

Exercises:
1. Q22: open the SSE stream with curl, Ctrl-C after 2 tokens, and confirm in logs/ledger that generation
   stopped. Then reconnect with `-H "Last-Event-ID: 3"` and the same stream_id.
2. Q25: write a one-page design for 1M DAU chat: API gateway, auth + rate limits per user/tier,
   conversation store, streaming tier, model gateway (routing, fallbacks across regions/providers,
   quotas), caching, evals+monitoring, cost per DAU. Use the numbers from Part B.
3. Q24: what metrics would you guard on for a support bot? Which ones are leading vs lagging?
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

from lab.ops.prompt_registry import PromptRegistry
from lab.serving.capacity import chat_traffic, plan


def part_a() -> None:
    print("\n== A. Prompt rollout + rollback (Q24)")
    reg = PromptRegistry()
    v1 = reg.register("support", "You are a helpful LaneMarket agent. Cite sources.", "claude-haiku-5-5", "baseline")
    reg.set_alias("support", "prod", v1)
    v2 = reg.register("support", "You are a friendly LaneMarket agent! Be brief.", "claude-haiku-5-5", "shorter answers")
    reg.start_canary("support", v2, pct=0.10)
    served = defaultdict(int)
    for uid in range(1000):
        served[reg.resolve("support", user_id=str(uid)).version] += 1
    print("traffic split:", dict(served), f"(v1={v1}, v2={v2})")
    print("guard with 50 samples:", reg.guard("support", prod_metric=0.91, canary_metric=0.84, samples=50))
    print("guard with 400 samples:", reg.guard("support", prod_metric=0.91, canary_metric=0.84, samples=400))
    print("prod now:", reg.aliases["support"]["prod"], "| canary pct:", reg.canary_pct["support"])
    print("audit:", [(e["event"], e["version"], e.get("reason", "")) for e in reg.audit])


def part_b() -> None:
    print("\n== B. Capacity (Q21, Q25)")
    for wb, label in [(2, "fp16"), (1, "int8"), (0.5, "int4")]:
        print(f"  8B on 24GB, {label}:", plan("llama-3.1-8b", gpu_gb=24, weight_bytes=wb))
    print("  70B on 2x80GB fp16:", plan("llama-3.1-70b", gpu_gb=160, weight_bytes=2))
    print("  1M DAU:", chat_traffic())


def part_c(path: str = "traces/agent.jsonl") -> None:
    print("\n== C. Trace analytics (Q23)")
    if not os.path.exists(path):
        print("  no traces yet: run labs.w2_04_agent first")
        return
    agg = defaultdict(lambda: {"n": 0, "ms": 0.0, "cost": 0.0, "errors": 0})
    for line in open(path):
        s = json.loads(line)
        key = s["name"] + (":" + s["attrs"]["tool"] if "tool" in s["attrs"] else "")
        a = agg[key]
        a["n"] += 1
        a["ms"] += (s["end"] - s["start"]) * 1000
        a["cost"] += s["attrs"].get("cost_usd", 0)
        a["errors"] += bool(s["attrs"].get("error"))
    for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["ms"]):
        print(f"  {k:28} n={a['n']:3} avg={a['ms'] / a['n']:7.0f}ms cost=${a['cost']:.4f} errors={a['errors']}")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
