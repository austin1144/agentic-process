"""Week 2 / Lab 6 — Evals and LLM-as-a-judge.  Questions: Q15, Q16.  Needs ANTHROPIC_API_KEY.

    python -m labs.w2_06_evals --calibrate      # Q16: is the judge trustworthy?
    python -m labs.w2_06_evals --suite          # Q15: run the support-bot suite, save baseline
    python -m labs.w2_06_evals --suite --compare

Order matters: calibrate the judge BEFORE using it to grade the suite. A judge that agrees with
humans 60% of the time makes every number downstream meaningless.

Exercises:
1. Calibration: remove "Length and tone do not matter" from the rubric and re-run. Does the verbose
   wrong answer start passing? (verbosity bias)
2. Swap the judge to the cheap model. How much kappa do you lose for how much cost saved?
3. Add 10 cases from real (redacted) OPENLANE-style tickets to eval_cases.jsonl. Which category is weakest?
4. Change the agent system prompt, re-run with --compare. Would you ship?
"""
from __future__ import annotations

import argparse
import json
import os

from lab.agents.agent import Agent
from lab.agents.domain_tools import build_registry
from lab.evals.judge import Judge, cohen_kappa
from lab.evals.suite import compare_to_baseline, load_cases, run_suite
from lab.llm import ClaudeLLM

BASELINE = "data/baseline_results.json"


def calibrate(llm) -> None:
    judge = Judge(llm)
    rows = [json.loads(l) for l in open("data/judge_calibration.jsonl")]
    human, got = [], []
    for r in rows:
        g = judge.grade(r["q"], r["answer"], r["ref"])
        human.append(r["human"])
        got.append(g["verdict"])
        flag = "" if g["verdict"] == r["human"] else "   <-- DISAGREE"
        print(f"  human={r['human']:4} judge={g['verdict']:4} | {r['answer'][:60]}{flag}")
    print("calibration:", cohen_kappa(human, got))
    print("pairwise w/ position swap:",
          judge.compare(rows[0]["q"], rows[2]["answer"], rows[0]["answer"]), "(expect B)")


def suite(llm, compare: bool) -> None:
    agent = Agent(llm, build_registry())

    def sut(text: str):
        r = agent.run(text)
        return r.answer, r.tool_calls

    report = run_suite(load_cases("data/eval_cases.jsonl"), sut, judge=Judge(llm))
    print("pass rate:", report["pass_rate"], report["by_category"])
    for r in report["results"]:
        if not r["pass"]:
            print(f"  FAIL {r['id']}: {r['failed_checks']}")
    if compare and os.path.exists(BASELINE):
        print("vs baseline:", compare_to_baseline(report, json.load(open(BASELINE))))
    else:
        json.dump(report, open(BASELINE, "w"), indent=1)
        print("saved baseline ->", BASELINE)
    print(llm.ledger.summary())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    llm = ClaudeLLM()
    if a.calibrate or not a.suite:
        calibrate(llm)
    if a.suite:
        suite(llm, a.compare)
