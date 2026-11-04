"""Eval suite for a customer support bot (Q15).

Structure that holds up in production:
- Cases are DATA (JSONL), tagged by category: policy_fact, account_action, out_of_scope,
  escalation, adversarial/injection, multilingual, PII. Sample real (redacted) tickets,
  weighted toward high-volume and high-risk intents.
- Each case has assertions, cheapest first:
    contains / not_contains / regex  -> deterministic, free
    tool_called / tool_not_called    -> did the agent take the right action?
    judge                            -> rubric grade for open-ended quality
- Report pass rate per category (an overall average hides regressions), cost, latency.
- Compare against a saved baseline; a prompt/model change ships only if no category
  regresses beyond tolerance. Run in CI on every prompt change.
- Online: sample production traffic, judge it, and feed failures back as new cases.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Case:
    id: str
    input: str
    category: str
    reference: str = ""
    assertions: list[dict] = field(default_factory=list)


def load_cases(path: str) -> list[Case]:
    with open(path) as f:
        return [Case(**json.loads(line)) for line in f if line.strip()]


def check(assertion: dict, output: str, tool_calls: list[dict], case: Case, judge) -> tuple[bool, str]:
    t = assertion["type"]
    v = assertion.get("value", "")
    if t == "contains":
        return v.lower() in output.lower(), f"contains '{v}'"
    if t == "not_contains":
        return v.lower() not in output.lower(), f"not_contains '{v}'"
    if t == "regex":
        return bool(re.search(v, output, re.I)), f"regex {v}"
    if t == "tool_called":
        return any(c["tool"] == v for c in tool_calls), f"tool_called {v}"
    if t == "tool_not_called":
        return all(c["tool"] != v for c in tool_calls), f"tool_not_called {v}"
    if t == "judge":
        if judge is None:
            return True, "judge skipped"
        g = judge.grade(case.input, output, case.reference)
        return g["verdict"] == "pass", f"judge: {g['reasoning'][:120]}"
    raise ValueError(f"unknown assertion {t}")


def run_suite(cases: list[Case], system_under_test: Callable[[str], tuple[str, list[dict]]], judge=None) -> dict:
    """system_under_test(input) -> (output_text, tool_calls)"""
    results = []
    for c in cases:
        t0 = time.perf_counter()
        try:
            out, calls = system_under_test(c.input)
            err = None
        except Exception as e:
            out, calls, err = "", [], f"{type(e).__name__}: {e}"
        checks = [check(a, out, calls, c, judge) for a in c.assertions] if err is None else [(False, err)]
        results.append({"id": c.id, "category": c.category, "pass": all(ok for ok, _ in checks),
                        "failed_checks": [why for ok, why in checks if not ok], "latency_s": round(time.perf_counter() - t0, 2),
                        "output": out[:300]})
    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r["pass"])
    return {"pass_rate": round(sum(r["pass"] for r in results) / len(results), 3),
            "by_category": {k: round(sum(v) / len(v), 3) for k, v in by_cat.items()},
            "results": results}


def compare_to_baseline(current: dict, baseline: dict, tolerance: float = 0.05) -> dict[str, Any]:
    regressions = {k: (baseline["by_category"][k], v) for k, v in current["by_category"].items()
                   if k in baseline["by_category"] and v < baseline["by_category"][k] - tolerance}
    return {"ship": not regressions, "regressions": regressions}
