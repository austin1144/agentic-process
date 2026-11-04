"""Cheap-vs-smart model router (Q9, Q6).

Three routing strategies, in increasing cost and accuracy:
1. Rules: length, keywords, task type. Zero latency, brittle.
2. Classifier: the cheap model labels difficulty (or a small trained classifier on logged
   traffic; this is where your classic ML skills pay off: label with the smart model offline,
   train logistic regression on embeddings, serve in <5 ms).
3. Cascade: cheap model answers with a self-reported confidence / verifier check;
   escalate to the smart model only when it fails. Pays double on escalations.

What to measure: % routed cheap, quality on each route vs "always smart" baseline,
escalation rate, blended cost per request, and p95 latency.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import settings

HARD_SIGNALS = re.compile(r"\b(why|compare|explain|calculate|if .* then|should i|trade[- ]?off|plan|multi|step)\b", re.I)

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"difficulty": {"type": "string", "enum": ["easy", "hard"]}, "reason": {"type": "string"}},
    "required": ["difficulty", "reason"],
    "additionalProperties": False,
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["answer", "confidence"],
    "additionalProperties": False,
}


@dataclass
class Decision:
    model: str
    strategy: str
    reason: str


class Router:
    def __init__(self, llm, cheap: str | None = None, smart: str | None = None, strategy: str = "rules",
                 confidence_floor: float = 0.7):
        self.llm, self.strategy, self.floor = llm, strategy, confidence_floor
        self.cheap, self.smart = cheap or settings.cheap_model, smart or settings.smart_model
        self.log: list[Decision] = []

    def decide(self, query: str) -> Decision:
        if self.strategy == "rules":
            hard = len(query.split()) > 40 or bool(HARD_SIGNALS.search(query))
            d = Decision(self.smart if hard else self.cheap, "rules", "hard signal" if hard else "short/simple")
        elif self.strategy == "classifier":
            r = self.llm.complete([{"role": "user", "content": f"Classify the difficulty of answering this customer request. "
                                    f"'hard' = needs multi-step reasoning, calculation, or policy interpretation.\n\n{query}"}],
                                  model=self.cheap, json_schema=CLASSIFY_SCHEMA, max_tokens=100, tag="route")
            j = r.json()
            d = Decision(self.smart if j["difficulty"] == "hard" else self.cheap, "classifier", j["reason"])
        else:
            raise ValueError("use answer() for cascade")
        self.log.append(d)
        return d

    def answer(self, query: str, system: str = "") -> tuple[str, Decision]:
        if self.strategy != "cascade":
            d = self.decide(query)
            return self.llm.complete([{"role": "user", "content": query}], system=system, model=d.model, tag="routed").text, d
        r = self.llm.complete([{"role": "user", "content": query + "\n\nGive your answer and a confidence 0-1 that it is correct and complete."}],
                              system=system, model=self.cheap, json_schema=ANSWER_SCHEMA, tag="cascade-cheap")
        j = r.json()
        if j["confidence"] >= self.floor:
            d = Decision(self.cheap, "cascade", f"confidence {j['confidence']:.2f}")
            self.log.append(d)
            return j["answer"], d
        d = Decision(self.smart, "cascade", f"escalated, confidence {j['confidence']:.2f}")
        self.log.append(d)
        return self.llm.complete([{"role": "user", "content": query}], system=system, model=self.smart, tag="cascade-smart").text, d

    def share_cheap(self) -> float:
        return sum(d.model == self.cheap for d in self.log) / len(self.log) if self.log else 0.0
