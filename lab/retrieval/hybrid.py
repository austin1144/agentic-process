"""Hybrid search (Q4). Two fusion methods, and why you'd pick each:

- Reciprocal Rank Fusion: score = sum 1/(k + rank). Ignores raw scores, so no need to
  calibrate BM25 (unbounded) against cosine (-1..1). Robust default. k=60 is conventional.
- Weighted score fusion: alpha * norm(dense) + (1-alpha) * norm(bm25). Tunable per query
  type, but needs score normalization and a labeled set to tune alpha.
"""
from __future__ import annotations

from .bm25 import BM25
from .chunking import Chunk
from .dense import DenseIndex, Embedder


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _minmax(pairs: list[tuple[int, float]]) -> dict[int, float]:
    if not pairs:
        return {}
    vals = [s for _, s in pairs]
    lo, hi = min(vals), max(vals)
    return {i: (s - lo) / (hi - lo) if hi > lo else 1.0 for i, s in pairs}


class Retriever:
    """mode: 'bm25' | 'dense' | 'hybrid' (RRF) | 'weighted'"""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, mode: str = "hybrid", alpha: float = 0.5):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseIndex(texts, embedder)
        self.mode, self.alpha = mode, alpha

    def search(self, query: str, k: int = 5, candidates: int = 50) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            hits = self.bm25.search(query, k)
        elif self.mode == "dense":
            hits = self.dense.search(query, k)
        elif self.mode == "weighted":
            b = _minmax(self.bm25.search(query, candidates))
            d = _minmax(self.dense.search(query, candidates))
            fused = {i: self.alpha * d.get(i, 0) + (1 - self.alpha) * b.get(i, 0) for i in set(b) | set(d)}
            hits = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        else:
            b = [i for i, _ in self.bm25.search(query, candidates)]
            d = [i for i, _ in self.dense.search(query, candidates)]
            hits = rrf([b, d])[:k]
        return [(self.chunks[i], s) for i, s in hits]
