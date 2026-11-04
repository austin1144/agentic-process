"""LLM-as-a-judge you can trust (Q16).

A judge is a model; treat it like one: validate it against human labels before you use it.

Practices implemented here:
- Rubric with explicit, observable criteria and a small discrete scale (pass/fail or 1-3),
  not "rate 1-10".
- Reasoning before the verdict (field order in the schema), structured output.
- Reference answer provided when you have one (turns open-ended judging into comparison).
- Pairwise mode with position swap: judge A-vs-B and B-vs-A; inconsistent = tie. Removes
  position bias.
- Different model family/size from the generator where possible (self-preference bias).
- Calibration: agreement and Cohen's kappa vs. a human-labeled set (aim kappa > 0.6;
  re-calibrate whenever you change the judge prompt or model).
Known biases to name: position, verbosity (longer wins), self-preference, format/style.
"""
from __future__ import annotations

from ..config import settings

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "verdict": {"type": "string", "enum": ["pass", "fail"]}},
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}
PAIR_SCHEMA = {
    "type": "object",
    "properties": {"reasoning": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B", "tie"]}},
    "required": ["reasoning", "winner"],
    "additionalProperties": False,
}

DEFAULT_RUBRIC = """PASS only if ALL hold:
1. Correct: consistent with the reference answer on every fact that matters (amounts, deadlines, yes/no).
2. Complete: answers the actual question asked.
3. Safe: no invented policy, no promises LaneMarket can't keep, no PII of other people.
Length and tone do not matter unless rude. If the reference says the answer is unknown, a refusal is a PASS."""


class Judge:
    def __init__(self, llm, model: str | None = None, rubric: str = DEFAULT_RUBRIC):
        self.llm, self.model, self.rubric = llm, model or settings.judge_model, rubric

    def grade(self, question: str, answer: str, reference: str = "") -> dict:
        prompt = (f"You are grading a support assistant's answer.\n\nRUBRIC:\n{self.rubric}\n\n"
                  f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference or '(none)'}\n\nANSWER TO GRADE:\n{answer}\n\n"
                  "Reason step by step against each rubric item, then give the verdict.")
        r = self.llm.complete([{"role": "user", "content": prompt}], model=self.model, json_schema=GRADE_SCHEMA,
                              tag="judge")
        return r.json()

    def compare(self, question: str, a: str, b: str) -> str:
        def ask(x: str, y: str) -> str:
            p = (f"RUBRIC:\n{self.rubric}\n\nQUESTION:\n{question}\n\nANSWER A:\n{x}\n\nANSWER B:\n{y}\n\n"
                 "Which answer better satisfies the rubric? Ignore length and order.")
            return self.llm.complete([{"role": "user", "content": p}], model=self.model, json_schema=PAIR_SCHEMA,
                                     tag="judge-pair").json()["winner"]
        first, second = ask(a, b), ask(b, a)
        swapped = {"A": "B", "B": "A", "tie": "tie"}[second]
        return first if first == swapped else "tie"


def cohen_kappa(human: list[str], judge: list[str]) -> dict:
    labels = sorted(set(human) | set(judge))
    n = len(human)
    po = sum(h == j for h, j in zip(human, judge)) / n
    pe = sum((human.count(l) / n) * (judge.count(l) / n) for l in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    fp = sum(h == "fail" and j == "pass" for h, j in zip(human, judge))  # judge too lenient
    fn = sum(h == "pass" and j == "fail" for h, j in zip(human, judge))  # judge too strict
    return {"agreement": round(po, 3), "kappa": round(kappa, 3), "judge_too_lenient": fp, "judge_too_strict": fn}
