"""Rerankers (Q5). Retrieve wide (top 50, cheap, recall-oriented), rerank narrow
(top 5, expensive, precision-oriented).

- CrossEncoderReranker: scores (query, chunk) jointly. ~20-100 ms for 50 pairs on CPU
  with a small model. pip install sentence-transformers.
- LLMReranker: asks Claude to score relevance 0-3 with structured output. Higher quality
  on reasoning-heavy queries, but adds a model call (latency + $). A good interview point:
  measure whether the quality gain pays for its latency on YOUR query mix.
"""
from __future__ import annotations

from .chunking import Chunk


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.model.predict([(query, c.text) for c, _ in hits])
        ranked = sorted(zip([c for c, _ in hits], scores), key=lambda x: -x[1])
        return [(c, float(s)) for c, s in ranked[:k]]


SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "integer"}, "relevance": {"type": "integer"}}, "required": ["id", "relevance"],
        "additionalProperties": False}}},
    "required": ["scores"],
    "additionalProperties": False,
}


class LLMReranker:
    def __init__(self, llm, model: str | None = None):
        self.llm, self.model = llm, model

    def rerank(self, query: str, hits: list[tuple[Chunk, float]], k: int = 5) -> list[tuple[Chunk, float]]:
        listing = "\n".join(f"[{i}] {c.text[:500]}" for i, (c, _) in enumerate(hits))
        prompt = (
            "Rate how well each passage answers the query. 3 = directly answers, 2 = partially, "
            "1 = related topic, 0 = irrelevant. Return a score for every id.\n\n"
            f"Query: {query}\n\nPassages:\n{listing}"
        )
        r = self.llm.complete([{"role": "user", "content": prompt}], model=self.model, json_schema=SCHEMA, tag="rerank")
        rel = {s["id"]: s["relevance"] for s in r.json()["scores"]}
        # Stable tie-break by original retrieval rank.
        order = sorted(range(len(hits)), key=lambda i: (-rel.get(i, 0), i))
        return [(hits[i][0], float(rel.get(i, 0))) for i in order[:k]]
