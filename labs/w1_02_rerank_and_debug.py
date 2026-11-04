"""Week 1 / Lab 2 — Rerank, then debug a RAG end to end.  Questions: Q2, Q5, (Q14).

    python -m labs.w1_02_rerank_and_debug --rerank llm        # needs ANTHROPIC_API_KEY
    python -m labs.w1_02_rerank_and_debug --rerank cross      # needs sentence-transformers
    python -m labs.w1_02_rerank_and_debug --rag               # full RAG + failure diagnosis

Part A (Q5): Did the reranker help?  Don't eyeball it:
- Same eval set, same candidates (top 30), compare recall@3 / MRR with and without reranking.
- Paired bootstrap over questions: is the gain bigger than noise? With 18 questions, often not.
  That's a finding: "I need ~200 labeled queries before I can claim a 3-point gain."
- Report the cost side too: added p50/p95 latency and $ per query (from the ledger).

Part B (Q2): Debug wrong answers. Each failure is bucketed by the first stage that broke:
retrieval_miss / ranking_miss / context_miss. The fix depends on the bucket, not on the symptom.

Exercises:
1. Break the system on purpose: switch to `fixed` chunking with size 20. Which bucket grows?
2. Reorder context so the best chunk is in the middle of 10. Does context_miss grow? (lost-in-the-middle)
3. Add query rewriting (cheap model turns "take my bid back" into policy language) before retrieval.
   Measure recall change and added latency.
"""
from __future__ import annotations

import argparse
from collections import Counter

from lab.config import settings
from lab.data import load_corpus, load_eval_set
from lab.llm import ClaudeLLM
from lab.rag import RAG, diagnose
from lab.retrieval.chunking import chunk_corpus
from lab.retrieval.hybrid import Retriever
from lab.retrieval.metrics import evaluate, paired_bootstrap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", choices=["none", "llm", "cross"], default="llm")
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--chunker", default="clause")
    a = ap.parse_args()

    docs, ev = load_corpus(), load_eval_set()
    retriever = Retriever(chunk_corpus(docs, a.chunker), mode="hybrid")
    llm = ClaudeLLM()

    reranker = None
    if a.rerank == "llm":
        from lab.retrieval.rerank import LLMReranker
        reranker = LLMReranker(llm, model=settings.cheap_model)
    elif a.rerank == "cross":
        from lab.retrieval.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()

    base = evaluate(retriever, ev, k=3)
    print("baseline:", {k: v for k, v in base.items() if k != "rows"})
    if reranker:
        llm.ledger.reset()
        rr = evaluate(retriever, ev, k=3, reranker=reranker, candidates=30)
        print("reranked:", {k: v for k, v in rr.items() if k != "rows"})
        print("bootstrap MRR (reranked vs base):", paired_bootstrap([r["mrr"] for r in base["rows"]], [r["mrr"] for r in rr["rows"]]))
        print("rerank cost/latency:", llm.ledger.summary())

    if a.rag:
        llm.ledger.reset()
        rag = RAG(retriever, llm, reranker=reranker, k=3, model=settings.cheap_model)
        buckets = Counter()
        for ex in ev:
            t = rag.answer(ex["q"])
            b = diagnose(t, ex["gold"], ex["answer"])
            buckets[b] += 1
            if b != "correct":
                print(f"\n[{b}] {ex['q']}\n  expected: {ex['answer']}\n  got: {t.answer[:200]}")
                print(f"  top context: {[c.id for c, _ in t.context]}")
        print("\nfailure buckets:", dict(buckets))
        print("note: 'context_miss' uses substring match on the expected answer; swap in Judge for real grading (Lab 6).")
        print(llm.ledger.summary())


if __name__ == "__main__":
    main()
