"""RAG pipeline with a stage-by-stage trace, plus a failure classifier (Q1, Q2, Q14).

The single most useful habit for "your RAG gives wrong answers, debug it":
classify each failure by the FIRST stage that broke, then fix that stage.

    retrieval_miss   gold evidence not in the top-N candidates  -> chunking, query rewrite, hybrid, embeddings
    ranking_miss     in top-N but cut before top-k              -> reranker, k, fusion weights
    context_miss     in context but answer still wrong          -> prompt, context order, model size
    grounding_fail   answer cites things not in context         -> grounding check, abstain rule
    correct
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .retrieval.chunking import Chunk
from .retrieval.metrics import is_relevant

SYSTEM = """You answer questions for LaneMarket buyers using ONLY the provided sources.
Rules:
- Cite every claim with the source id in square brackets, e.g. [3].
- If the sources do not contain the answer, reply exactly: "I don't know based on the available documents."
- Be concise: one to three sentences."""


@dataclass
class RAGTrace:
    query: str
    candidates: list[tuple[Chunk, float]] = field(default_factory=list)
    context: list[tuple[Chunk, float]] = field(default_factory=list)
    prompt: str = ""
    answer: str = ""


class RAG:
    def __init__(self, retriever, llm, reranker=None, k: int = 5, candidates: int = 30, model: str | None = None):
        self.retriever, self.llm, self.reranker = retriever, llm, reranker
        self.k, self.n_candidates, self.model = k, candidates, model

    def retrieve(self, query: str, trace: RAGTrace) -> list[tuple[Chunk, float]]:
        trace.candidates = self.retriever.search(query, k=self.n_candidates)
        ctx = self.reranker.rerank(query, trace.candidates, k=self.k) if self.reranker else trace.candidates[: self.k]
        trace.context = ctx
        return ctx

    @staticmethod
    def format_context(ctx: list[tuple[Chunk, float]]) -> str:
        return "\n\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(ctx))

    def answer(self, query: str) -> RAGTrace:
        trace = RAGTrace(query)
        ctx = self.retrieve(query, trace)
        trace.prompt = f"Sources:\n{self.format_context(ctx)}\n\nQuestion: {query}"
        r = self.llm.complete([{"role": "user", "content": trace.prompt}], system=SYSTEM, model=self.model,
                              cache_system=True, tag="rag")
        trace.answer = r.text
        return trace


def diagnose(trace: RAGTrace, gold: list[str], expected: str, judge=None) -> str:
    in_cands = any(is_relevant(c.text, gold) for c, _ in trace.candidates)
    in_ctx = any(is_relevant(c.text, gold) for c, _ in trace.context)
    if not in_cands:
        return "retrieval_miss"
    if not in_ctx:
        return "ranking_miss"
    ok = judge(trace.query, expected, trace.answer) if judge else expected.lower() in trace.answer.lower()
    return "correct" if ok else "context_miss"
