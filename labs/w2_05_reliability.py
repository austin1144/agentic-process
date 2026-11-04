"""Week 2 / Lab 5 — Structured output and hallucinations.  Questions: Q13, Q14.  Needs ANTHROPIC_API_KEY.

    python -m labs.w2_05_reliability

Part A (Q13): extract a structured claim from messy buyer emails three ways (native schema, forced
tool, parse+repair). Compare failure rate, repair rate, latency. Then add a semantic validator.
Part B (Q14): answer with RAG, then run the three detectors (citations, numbers, claim verification)
on a good answer and a deliberately corrupted one.

Exercises:
1. Set max_tokens=30 on the native call. What breaks and how do you detect it? (stop_reason)
2. Add a pydantic validator: claim_amount_eur must be > 0 and < 100000; damage_type in a fixed enum.
   Schema-valid != business-valid.
3. Create 10 questions whose answer is NOT in the corpus. Measure abstention rate. Then remove the
   abstain rule from the RAG system prompt and measure again.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from lab.config import settings
from lab.data import load_corpus
from lab.llm import ClaudeLLM
from lab.rag import RAG
from lab.reliability import hallucination as H
from lab.reliability import json_output as J
from lab.retrieval.chunking import chunk_corpus
from lab.retrieval.hybrid import Retriever


class Claim(BaseModel):
    lot: str = Field(description="LM-xxxxx")
    damage_type: Literal["cosmetic", "mechanical", "missing_item", "other"]
    component: str
    claim_amount_eur: float
    within_48h: bool


EMAILS = [
    "hey, picked up LM-24007 yesterday evening and the clutch is slipping badly. garage quote is 1.450 euro. pls fix",
    "Lot LM-24002 — there's a dent in the rear door NOT in the report!! Repair est EUR 280. Collected it 4 days ago.",
    "regarding lm-24011: spare key missing. what can u do. cost of new key around €190",
]


def part_a(llm) -> None:
    print("\n== A. Always-valid JSON (Q13)")
    for name, fn in [("native", J.native), ("tool", J.via_tool), ("repair", J.with_repair)]:
        llm.ledger.reset()
        ok = 0
        for e in EMAILS:
            try:
                out = fn(llm, f"Extract the claim from this buyer email:\n{e}", Claim, model=settings.cheap_model)
                obj = out[0] if isinstance(out, tuple) else out
                ok += 1
                print(f"  [{name}] {obj.model_dump()}")
            except Exception as ex:
                print(f"  [{name}] FAIL {ex}")
        print(f"  {name}: {ok}/{len(EMAILS)} valid | {llm.ledger.summary()['p50_latency_s']}s p50")


def part_b(llm) -> None:
    print("\n== B. Hallucination detection (Q14)")
    rag = RAG(Retriever(chunk_corpus(load_corpus(), "clause")), llm, k=3, model=settings.cheap_model)
    t = rag.answer("What are the late payment penalties?")
    sources = rag.format_context(t.context)
    for label, ans in [("model answer", t.answer),
                       ("corrupted", t.answer.replace("1 percent", "5 percent").replace("1%", "5%").replace("75", "250")
                        + " You can also get a full refund within 30 days.")]:
        print(f"\n  -- {label}: {ans}")
        print("  citations:", H.citation_check(ans, len(t.context)))
        print("  unsupported numbers:", H.unsupported_numbers(ans, sources))
        v = H.verify_claims(llm, ans, sources, model=settings.smart_model)
        print("  faithfulness:", v["faithfulness"], [c["claim"][:60] for c in v["claims"] if c["verdict"] != "SUPPORTED"])


if __name__ == "__main__":
    llm = ClaudeLLM()
    part_a(llm)
    part_b(llm)
    print("\nLedger:", llm.ledger.summary())
