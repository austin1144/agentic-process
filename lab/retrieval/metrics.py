"""Retrieval metrics (Q2, Q5). Always report retrieval and generation quality separately,
otherwise you can't tell which stage to fix.

- recall@k: did any gold evidence appear in the top k? (Is the answer even reachable?)
- MRR: 1/rank of the first relevant hit. (How high is it?)
- nDCG@k: graded, position-discounted. Use when you have graded relevance labels.
"""
from __future__ import annotations

import math


def is_relevant(text: str, gold: list[str]) -> bool:
    t = text.lower()
    return any(g.lower() in t for g in gold)


def recall_at_k(texts: list[str], gold: list[str], k: int) -> float:
    return float(any(is_relevant(t, gold) for t in texts[:k]))


def mrr(texts: list[str], gold: list[str]) -> float:
    for i, t in enumerate(texts):
        if is_relevant(t, gold):
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(rels: list[float], k: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sorted(rels, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal[:k]))
    return dcg / idcg if idcg else 0.0


def evaluate(retriever, eval_set: list[dict], k: int = 5, reranker=None, candidates: int = 50) -> dict:
    rows = []
    for ex in eval_set:
        hits = retriever.search(ex["q"], k=candidates if reranker else k)
        if reranker:
            hits = reranker.rerank(ex["q"], hits, k=k)
        texts = [c.text for c, _ in hits]
        rows.append({"q": ex["q"], "kind": ex.get("kind", ""), "recall": recall_at_k(texts, ex["gold"], k), "mrr": mrr(texts, ex["gold"])})
    by_kind: dict[str, list[float]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r["recall"])
    return {
        f"recall@{k}": round(sum(r["recall"] for r in rows) / len(rows), 3),
        "mrr": round(sum(r["mrr"] for r in rows) / len(rows), 3),
        "recall_by_kind": {kd: round(sum(v) / len(v), 2) for kd, v in by_kind.items()},
        "rows": rows,
    }


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict:
    """Is B better than A, or is it noise? Resample questions; report P(B > A) and mean delta.
    With 18 questions you will often find 'not significant'. That's the honest answer."""
    import random

    rng = random.Random(seed)
    idx = list(range(len(a)))
    wins, deltas = 0, []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        d = sum(b[i] - a[i] for i in s) / len(s)
        deltas.append(d)
        wins += d > 0
    deltas.sort()
    return {"mean_delta": round(sum(b) / len(b) - sum(a) / len(a), 3), "p_b_better": round(wins / n, 3),
            "ci95": (round(deltas[int(0.025 * n)], 3), round(deltas[int(0.975 * n)], 3))}
