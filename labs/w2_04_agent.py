"""Week 2 / Lab 4 — Agents.  Questions: Q10, Q11, Q12, Q23.  Needs ANTHROPIC_API_KEY
(--offline runs the loop-detection demo with a scripted mock model).

    python -m labs.w2_04_agent
    python -m labs.w2_04_agent --offline

Part A (Q10): a real tool-using run, traced. Read the span tree: which step cost the most?
Part B (Q11): a tool that always says NOT_FOUND. Watch the controller detect the loop, nudge once,
              then stop gracefully. Then fix the ROOT cause: tool description + "not found" semantics.
Part C (Q12): memory. The user states a fact in session 1; session 2 uses it without being told.

Exercises:
1. Remove "Returns NOT_FOUND if the lot doesn't exist" from get_vehicle's description. Does looping increase?
2. Add a `plan` step: first call asks the model for a numbered plan (structured output), then execute.
   When is plan-then-execute worth the extra call vs plain ReAct?
3. Make the agent multi-agent: a router agent hands off to a "claims" agent and a "pricing" agent.
   Add a `handoff` span attribute so the trace shows who did what (Q23).
4. Memory: add a "forget my language preference" path, and a conflict ("I'm in Ghent" then "we moved to Antwerp").
"""
from __future__ import annotations

import argparse

from lab.agents.agent import Agent
from lab.agents.domain_tools import build_registry
from lab.agents.memory import Memory
from lab.agents.tools import Tool, ToolRegistry
from lab.llm import MockLLM
from lab.ops.tracing import Tracer
from pydantic import BaseModel


def part_a(llm) -> None:
    print("\n== A. Tool-using agent (Q10, Q23)")
    tracer = Tracer(path="traces/agent.jsonl")
    agent = Agent(llm, build_registry(), tracer=tracer)
    res = agent.run("What's lot LM-24003 worth, and could I claim if the gearbox fails after I buy it?")
    print("answer:", res.answer)
    print("stop:", res.stop, "| steps:", res.steps, "| tools:", [c["tool"] for c in res.tool_calls])
    print(tracer.tree())


class Q(BaseModel):
    query: str


def part_b(llm) -> None:
    print("\n== B. Loop detection (Q11)")
    broken = ToolRegistry([Tool("lookup_invoice", "Look up an invoice.", Q, lambda query: "NO_RESULTS")])
    tracer = Tracer()
    agent = Agent(llm, broken, max_steps=10, tracer=tracer)
    res = agent.run("Find invoice INV-9 for me.")
    print("stop:", res.stop, "| steps:", res.steps, "| answer:", res.answer[:150])
    print(tracer.tree())


def part_c(llm) -> None:
    print("\n== C. Memory across sessions (Q12)")
    mem = Memory(llm)
    agent = Agent(llm, build_registry(), memory=mem)
    agent.run("Hi, we're a dealer in Ghent and we mostly buy vans. Please answer in Dutch from now on. What's the buyer fee?")
    print("facts stored:", {k: f.value for k, f in mem.facts.items()})
    res = agent.run("Hoe lang heb ik om een wagen op te halen?")  # new session: no history passed
    print("session 2 answer:", res.answer[:300])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.offline:
        # Scripted model that keeps calling the same tool: exercises the loop guard without an API key.
        part_b(MockLLM([{"tool": "lookup_invoice", "input": {"query": "INV-9"}}] * 20))
        return
    from lab.llm import ClaudeLLM

    llm = ClaudeLLM()
    part_a(llm)
    part_b(llm)
    part_c(llm)
    print("\nLedger:", llm.ledger.summary())


if __name__ == "__main__":
    main()
