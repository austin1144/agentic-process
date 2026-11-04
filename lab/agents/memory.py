"""Memory for a long-running assistant (Q12).

Three kinds, each with a different storage and retrieval policy:

| Type        | What                                  | Store                   | Read policy                    |
|-------------|---------------------------------------|-------------------------|--------------------------------|
| Working     | the current conversation              | message list            | sliding window + rolling summary |
| Semantic    | durable facts ("prefers Dutch", "dealer in Ghent") | key-value / vector store | top-k by relevance to the turn |
| Episodic    | past sessions / resolved tickets      | vector store w/ timestamps | retrieve similar episodes     |

Hard parts interviewers probe:
- Write policy: what is worth remembering? (extract facts with a cheap model, require
  user-stated, dedupe, and let newer facts supersede older ones rather than append forever).
- Conflicts and staleness: store `updated_at` and source; prefer newest; allow "forget".
- Privacy: user-visible, editable, deletable memory (GDPR right to erasure); no sensitive categories.
- Budget: memory competes with retrieval for context tokens; cap it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..retrieval.bm25 import BM25

FACT_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "object", "properties": {
        "key": {"type": "string", "description": "short snake_case topic, e.g. preferred_language"},
        "value": {"type": "string"}}, "required": ["key", "value"], "additionalProperties": False}}},
    "required": ["facts"],
    "additionalProperties": False,
}


@dataclass
class Fact:
    key: str
    value: str
    updated_at: float = field(default_factory=time.time)


class Memory:
    def __init__(self, llm=None, model: str | None = None, max_facts_in_prompt: int = 5):
        self.llm, self.model, self.k = llm, model, max_facts_in_prompt
        self.facts: dict[str, Fact] = {}
        self.episodes: list[str] = []

    # --- write path
    def remember(self, key: str, value: str) -> None:
        self.facts[key] = Fact(key, value)  # newer value supersedes older one for the same key

    def forget(self, key: str) -> bool:
        return self.facts.pop(key, None) is not None

    def observe(self, user_msg: str, answer: str) -> None:
        self.episodes.append(f"User: {user_msg}\nAssistant: {answer[:300]}")
        if not self.llm:
            return
        r = self.llm.complete([{"role": "user", "content": (
            "Extract durable facts the USER explicitly stated about themselves or their business "
            "(language, location, company, vehicle types they trade, preferences). Ignore one-off requests. "
            f"Return an empty list if none.\n\nUser said: {user_msg}")}],
            model=self.model, json_schema=FACT_SCHEMA, max_tokens=300, tag="memory-extract")
        for f in r.json().get("facts", []):
            self.remember(f["key"], f["value"])

    # --- read path
    def render(self, query: str) -> str:
        if not self.facts and not self.episodes:
            return ""
        facts = list(self.facts.values())
        if len(facts) > self.k:
            bm = BM25([f"{f.key} {f.value}" for f in facts])
            order = [i for i, _ in bm.search(query, self.k)] or list(range(self.k))
            facts = [facts[i] for i in order]
        out = "Known about this user:\n" + "\n".join(f"- {f.key}: {f.value}" for f in facts)
        if self.episodes:
            bm = BM25(self.episodes)
            hits = bm.search(query, 1)
            if hits:
                out += "\n\nRelevant past exchange:\n" + self.episodes[hits[0][0]]
        return out


def compact_history(llm, messages: list[dict], keep_last: int = 6, model: str | None = None) -> list[dict]:
    """Working-memory compaction: summarise everything except the last N turns."""
    if len(messages) <= keep_last:
        return messages
    old, recent = messages[:-keep_last], messages[-keep_last:]
    transcript = "\n".join(f"{m['role']}: {m['content'] if isinstance(m['content'], str) else '[tool exchange]'}" for m in old)
    s = llm.complete([{"role": "user", "content": f"Summarise this conversation so far in <=120 words, keeping decisions, open questions and IDs:\n{transcript}"}],
                     model=model, max_tokens=250, tag="compact").text
    # Keep the transcript valid: start `recent` at a plain user turn (never at an orphaned
    # tool_result whose tool_use got summarised away), then summary goes in as user turn + ack.
    while recent and not (recent[0]["role"] == "user" and isinstance(recent[0]["content"], str)):
        recent = recent[1:]
    return [{"role": "user", "content": f"[Summary of earlier conversation]\n{s}"},
            {"role": "assistant", "content": "Understood."}] + recent
