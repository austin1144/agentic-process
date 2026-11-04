"""Detect and reduce hallucinations (Q14).

Define it first: in RAG, a hallucination is a claim NOT SUPPORTED by the provided sources
(faithfulness), which is different from a claim that is factually wrong (correctness).
They need different fixes and different metrics.

Reduce (prevention):
- Retrieval quality first: most "hallucinations" are retrieval misses (see rag.diagnose).
- Explicit abstain instruction + reward abstaining in evals ("I don't know" is a pass when
  the sources lack the answer).
- Require citations per claim; quote-then-answer for high-stakes fields.
- Lower temperature, smaller scope prompts, structured outputs for facts.

Detect (verification), from cheap to expensive:
1. Citation check: every [n] must exist; sentences without a citation are flagged.
2. Lexical support: numbers/IDs in the answer must appear in the sources (cheap, catches
   the most damaging errors: wrong fees, dates, amounts).
3. LLM claim verification: split into atomic claims, judge each SUPPORTED / NOT_SUPPORTED
   against sources. Report faithfulness = supported / total.
Then act: block, regenerate, or answer with "I couldn't verify X".
"""
from __future__ import annotations

import re

NUM = re.compile(r"(?:EUR\s?)?\d[\d,.]*\s?(?:%|percent|km|days?|hours?|seconds?)?", re.I)


def citation_check(answer: str, n_sources: int) -> dict:
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.split()) > 3]
    uncited = [s for s in sentences if not re.search(r"\[\d+\]", s) and "don't know" not in s.lower()]
    return {"invalid_citations": [c for c in cited if c >= n_sources], "uncited_sentences": uncited}


def unsupported_numbers(answer: str, sources: str) -> list[str]:
    src = sources.lower().replace(",", "")
    out = []
    answer = re.sub(r"\[\d+\]", "", answer)  # citation markers are not claims
    for m in NUM.findall(answer):
        digits = re.sub(r"[^\d.]", "", m).strip(".")
        if digits and digits not in src:
            out.append(m.strip())
    return out


CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "object", "properties": {
        "claim": {"type": "string"},
        "verdict": {"type": "string", "enum": ["SUPPORTED", "NOT_SUPPORTED"]},
        "evidence": {"type": "string", "description": "verbatim quote from sources, or empty"}},
        "required": ["claim", "verdict", "evidence"], "additionalProperties": False}}},
    "required": ["claims"],
    "additionalProperties": False,
}


def verify_claims(llm, answer: str, sources: str, model: str | None = None) -> dict:
    prompt = ("Split the ANSWER into atomic factual claims. For each, decide whether the SOURCES support it. "
              "SUPPORTED only if a verbatim quote from SOURCES entails it; copy that quote into evidence.\n\n"
              f"SOURCES:\n{sources}\n\nANSWER:\n{answer}")
    r = llm.complete([{"role": "user", "content": prompt}], model=model, json_schema=CLAIMS_SCHEMA, tag="verify")
    claims = r.json()["claims"]
    # Guard the judge: a SUPPORTED verdict whose quote is not actually in the sources is downgraded.
    for c in claims:
        if c["verdict"] == "SUPPORTED" and c["evidence"] and c["evidence"].lower()[:60] not in sources.lower():
            c["verdict"], c["note"] = "NOT_SUPPORTED", "quoted evidence not found in sources"
    n = len(claims) or 1
    return {"faithfulness": round(sum(c["verdict"] == "SUPPORTED" for c in claims) / n, 3), "claims": claims}
