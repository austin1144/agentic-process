"""Week 1 / Lab 1 — Retrieval foundations.  Questions: Q1, Q3, Q4.  Runs offline.

    python -m labs.w1_01_retrieval
    python -m labs.w1_01_retrieval --st      # real embeddings (pip install sentence-transformers)

What to observe:
- Clause-aware chunking beats fixed-size on contract questions. Why? Each clause is one answer unit
  and carries its section header.
- BM25 is perfect on exact_id questions (VINs, lots, plates); dense is better on paraphrases.
- Hybrid (RRF) is rarely the best on every slice but is never the worst: that's the argument for it.

Exercises (do these, then explain the result out loud in 60 seconds):
1. Add a "small-to-big" variant: retrieve clauses, but pass the whole parent section to the LLM.
   When does that help and what does it cost in tokens?
2. Change fixed() size to 20 and 200. Plot recall@3 vs chunk size. Where's the knee?
3. Write 5 new eval questions that make BM25 fail and 5 that make dense fail.
4. Q1 at 10M docs: using dense.py's docstring, write down index memory for 768-d float32 vs int8
   vs binary, and which Azure AI Search / vector DB features you'd use (HNSW params, filters,
   sharding by tenant/date, incremental re-indexing). See interview/GUIDE.md Q1.
"""
from __future__ import annotations

import argparse

from lab.data import load_corpus, load_eval_set
from lab.retrieval.chunking import chunk_corpus
from lab.retrieval.dense import LSAEmbedder
from lab.retrieval.hybrid import Retriever
from lab.retrieval.metrics import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st", action="store_true", help="use sentence-transformers embeddings")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    docs, ev = load_corpus(), load_eval_set()

    def emb():
        if a.st:
            from lab.retrieval.dense import SentenceTransformerEmbedder
            return SentenceTransformerEmbedder()
        return LSAEmbedder()

    print(f"{'chunker':10} {'#chunks':>7} {'mode':8} {'recall@'+str(a.k):>9} {'mrr':>6}  by kind")
    for strat in ["fixed", "recursive", "clause"]:
        chunks = chunk_corpus(docs, strat)
        for mode in ["bm25", "dense", "hybrid", "weighted"]:
            m = evaluate(Retriever(chunks, emb(), mode=mode), ev, k=a.k)
            print(f"{strat:10} {len(chunks):7} {mode:8} {m[f'recall@{a.k}']:9.3f} {m['mrr']:6.3f}  {m['recall_by_kind']}")

    print("\nExample: where does each mode put the gold clause for a paraphrased question?")
    chunks = chunk_corpus(docs, "clause")
    q = "my bid went through by accident, can I take it back"
    for mode in ["bm25", "dense", "hybrid"]:
        top = Retriever(chunks, emb(), mode=mode).search(q, k=3)
        print(f"  {mode:7} -> {[c.id for c, _ in top]}")


if __name__ == "__main__":
    main()
