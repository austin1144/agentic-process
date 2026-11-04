"""Week 1 / Lab 3 — Cost and latency.  Questions: Q6, Q7, Q8, Q9.  Needs ANTHROPIC_API_KEY
(the semantic-cache part runs offline with --offline).

    python -m labs.w1_03_cost_latency
    python -m labs.w1_03_cost_latency --offline

A "70% cost cut" (Q6) is a stack of levers; measure each one's contribution on the ledger:
  1. Prompt caching for the stable prefix (system prompt, tools, docs): cached reads bill at ~10%.
  2. Routing: most traffic to the cheap model (Q9).
  3. Semantic cache: skip the call entirely for repeat questions (Q8).
  4. Fewer tokens: trim retrieved context (k=3 not 10), shorter outputs, structured outputs.
  5. Batch API (~50% off) for anything offline (evals, enrichment, backfills).
Quality guard: re-run the eval suite (Lab 6) after each lever. No eval = no claim.

TTFT (Q7) levers: streaming, smaller model, shorter prompt, prompt caching (prefix not recomputed),
region close to users, avoid sequential pre-calls (do routing/retrieval in parallel), and show
progress UI for tool steps.

Exercises:
1. Put the volatile part (question) BEFORE the docs in the prompt and watch the cache hit rate die. Explain why.
2. Find a semantic-cache threshold where "gearbox covered under 150k km?" and "...over 150k km?" collide.
   What does that tell you about caching answers to policy questions?
3. Run 30 mixed questions through the router (rules vs classifier vs cascade). Report % cheap,
   blended $/request, and quality vs always-smart on the eval set.
"""
from __future__ import annotations

import argparse
import time

from lab.config import settings
from lab.cost.semantic_cache import SemanticCache
from lab.data import CONTRACT, FAQS, load_corpus
from lab.retrieval.dense import LSAEmbedder

LONG_SYSTEM = ("You are LaneMarket's support assistant. Answer using these terms and FAQs.\n\n" + CONTRACT + "\n\n" +
               "\n".join(f"Q: {q}\nA: {a}" for q, a in FAQS)) * 2  # >minimum cacheable length (varies by model)


def demo_prompt_caching(llm) -> None:
    print("\n== Prompt caching (Q6, Q7)")
    for i in range(2):
        r = llm.complete([{"role": "user", "content": "What is the buyer fee?"}], system=LONG_SYSTEM,
                         model=settings.cheap_model, cache_system=True, max_tokens=80, tag=f"cache-{i}")
        u = r.usage
        print(f"call {i}: in={u.input_tokens} cache_write={u.cache_write} cache_read={u.cache_read} "
              f"latency={u.latency_s:.2f}s cost=${u.cost:.5f}")
    print("If cache_read is 0 on call 1, the prefix is below the model's minimum cacheable length.")


def demo_ttft(llm) -> None:
    print("\n== Time to first token (Q7)")
    for model in (settings.cheap_model, settings.smart_model):
        t0 = time.perf_counter()
        first = None
        for _ in llm.stream([{"role": "user", "content": "Explain proxy bidding in two sentences."}], model=model, max_tokens=120):
            if first is None:
                first = time.perf_counter() - t0
        print(f"{model}: TTFT={first:.2f}s total={time.perf_counter() - t0:.2f}s")


def demo_semantic_cache() -> None:
    print("\n== Semantic cache (Q8)")
    emb = LSAEmbedder(dims=48).fit([d.text for d in load_corpus()] + [q for q, _ in FAQS])
    cache = SemanticCache(emb.encode, threshold=0.85)
    scope = SemanticCache.scope("dealer-123", settings.cheap_model, "v1")
    cache.put("How much is the buyer fee?", "2.5% of hammer price, min EUR 150", scope)
    cache.put("Is the gearbox covered under 150,000 km?", "Yes, gearbox claims accepted below 150,000 km", scope)
    tests = ["how much is the buyer fee", "What's the fee for buyers?", "Is the gearbox covered over 150,000 km?",
             "How do I reset my password?"]
    for q in tests:
        ans, meta = cache.get(q, scope)
        print(f"  {q!r:45} -> {meta['type']:8} sim={meta.get('sim', 0):.2f} {('=> ' + ans) if ans else ''}")
    print("  other tenant, same question:", cache.get("How much is the buyer fee?", SemanticCache.scope("dealer-999", settings.cheap_model, "v1"))[1])
    print("  stats:", cache.stats.report())
    print("  Notice the 'over 150,000 km' hit if it happened: a confident WRONG answer. That's why policy answers need a high threshold + audit.")


def demo_router(llm) -> None:
    print("\n== Router (Q9)")
    from lab.cost.router import Router

    qs = ["What is the buyer fee?", "How do I reset my password?",
          "Compare the total cost if I pay 12 business days late on a EUR 8,000 car versus cancelling, and explain which is worse.",
          "Can I claim for a dent?"]
    for strat in ("rules", "classifier", "cascade"):
        llm.ledger.reset()
        router = Router(llm, strategy=strat)
        for q in qs:
            _, d = router.answer(q, system="Answer briefly. Buyer fee 2.5% min EUR150. Late: 1%/month + EUR75; cancel after 10 days, 10% fee.")
            print(f"  [{strat:10}] {d.model:20} {d.reason[:50]:50} | {q[:50]}")
        print(f"  {strat}: cheap share={router.share_cheap():.0%} cost={llm.ledger.summary()['total_cost_usd']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    demo_semantic_cache()
    if a.offline:
        return
    from lab.llm import ClaudeLLM

    llm = ClaudeLLM()
    demo_prompt_caching(llm)
    demo_ttft(llm)
    demo_router(llm)
    print("\nLedger:", llm.ledger.summary())


if __name__ == "__main__":
    main()
