"""Semantic cache with hit-rate tracking (Q8, Q6).

Design decisions worth saying out loud in an interview:
1. Two tiers: exact-match (hash of normalized prompt) first, then semantic (embedding
   similarity >= threshold). Exact is free and never wrong.
2. Scope keys: cache entries are partitioned by (tenant, model, prompt_version). A prompt
   change MUST invalidate old answers, and one customer's answer must never leak to another.
3. Threshold is a precision/recall knob. Too low = wrong answers served confidently
   ("Is gearbox covered under 150k km?" vs "over 150k km" embed almost identically!).
   Tune it on labeled pairs and sample hits for human audit (false-hit rate).
4. TTL: answers based on changing data (prices, stock) need short TTLs.
5. Don't cache personalised or tool-using responses unless the key includes those inputs.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field

import numpy as np


def _normalize(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


@dataclass
class CacheStats:
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    audited: int = 0
    false_hits: int = 0
    similarities: list[float] = field(default_factory=list)

    @property
    def lookups(self) -> int:
        return self.exact_hits + self.semantic_hits + self.misses

    @property
    def hit_rate(self) -> float:
        return (self.exact_hits + self.semantic_hits) / self.lookups if self.lookups else 0.0

    @property
    def false_hit_rate(self) -> float:
        return self.false_hits / self.audited if self.audited else 0.0

    def report(self) -> dict:
        return {"lookups": self.lookups, "hit_rate": round(self.hit_rate, 3), "exact": self.exact_hits,
                "semantic": self.semantic_hits, "misses": self.misses,
                "false_hit_rate_audited": round(self.false_hit_rate, 3)}


@dataclass
class Entry:
    query: str
    answer: str
    vec: np.ndarray
    created: float
    scope: str


class SemanticCache:
    def __init__(self, embed_fn, threshold: float = 0.92, ttl_s: float = 24 * 3600, max_entries: int = 10_000):
        self.embed_fn, self.threshold, self.ttl, self.max = embed_fn, threshold, ttl_s, max_entries
        self.exact: dict[str, Entry] = {}
        self.entries: list[Entry] = []
        self.stats = CacheStats()

    @staticmethod
    def scope(tenant: str = "default", model: str = "", prompt_version: str = "") -> str:
        return f"{tenant}|{model}|{prompt_version}"

    def _key(self, q: str, scope: str) -> str:
        return hashlib.sha256(f"{scope}::{_normalize(q)}".encode()).hexdigest()

    def get(self, q: str, scope: str = "default||") -> tuple[str | None, dict]:
        now = time.time()
        e = self.exact.get(self._key(q, scope))
        if e and now - e.created < self.ttl:
            self.stats.exact_hits += 1
            return e.answer, {"type": "exact", "sim": 1.0, "matched": e.query}
        live = [x for x in self.entries if x.scope == scope and now - x.created < self.ttl]
        if live:
            v = self.embed_fn([q])[0]
            sims = np.array([x.vec @ v for x in live])
            i = int(np.argmax(sims))
            self.stats.similarities.append(float(sims[i]))
            if sims[i] >= self.threshold:
                self.stats.semantic_hits += 1
                return live[i].answer, {"type": "semantic", "sim": float(sims[i]), "matched": live[i].query}
        self.stats.misses += 1
        return None, {"type": "miss"}

    def put(self, q: str, answer: str, scope: str = "default||") -> None:
        e = Entry(q, answer, self.embed_fn([q])[0], time.time(), scope)
        self.exact[self._key(q, scope)] = e
        self.entries.append(e)
        if len(self.entries) > self.max:  # simple FIFO eviction; LRU in production
            old = self.entries.pop(0)
            self.exact.pop(self._key(old.query, old.scope), None)

    def record_audit(self, was_correct: bool) -> None:
        """Call after a human/judge reviews a sampled semantic hit."""
        self.stats.audited += 1
        self.stats.false_hits += not was_correct

    def invalidate(self, scope_prefix: str) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if not e.scope.startswith(scope_prefix)]
        self.exact = {k: e for k, e in self.exact.items() if not e.scope.startswith(scope_prefix)}
        return before - len(self.entries)
