"""A tool-using agent loop you can reason about (Q10, Q11, Q17, Q23).

    while not done:
        response = model(history, tools)
        if no tool calls: return answer
        for each tool call: check policy -> run (validated, timed out) -> append tool_result

Guards against the classic failure modes (Q11, "your agent gets stuck in a loop"):
- max_steps and max_cost_usd hard budgets.
- Repeat detection: the same (tool, args) signature N times = stuck.
- Oscillation detection: A, B, A, B patterns.
- Consecutive-error limit: the model keeps calling a tool wrong.
- On first detection, inject ONE corrective nudge (what it already tried, what to do
  differently, or answer with what it has). On second, stop and return a graceful fallback.
Root causes to fix beyond the guard: vague tool descriptions, tools that return empty
results without saying so, missing "not found" semantics, no stop criterion in the prompt.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..ops.tracing import NOOP, Tracer
from ..security.injection import SYSTEM_RULES, Policy, injection_score, spotlight
from .tools import ToolRegistry, call_signature

DEFAULT_SYSTEM = """You are a support agent for LaneMarket, a B2B used-car auction platform.
Use tools to look things up; never guess vehicle data or policy.
When you have enough information, answer concisely and stop calling tools.
If a tool returns no result twice, tell the user what you could not find."""


@dataclass
class AgentResult:
    answer: str
    steps: int
    stop: str  # "done" | "max_steps" | "budget" | "loop" | "errors"
    tool_calls: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, llm, tools: ToolRegistry, system: str = DEFAULT_SYSTEM, model: str | None = None,
                 max_steps: int = 8, max_cost_usd: float = 0.50, repeat_limit: int = 3, error_limit: int = 3,
                 policy: Policy | None = None, tracer: Tracer | None = None, memory=None):
        self.llm, self.tools, self.model = llm, tools, model
        self.system = system + "\n\n" + SYSTEM_RULES
        self.max_steps, self.max_cost, self.repeat_limit, self.error_limit = max_steps, max_cost_usd, repeat_limit, error_limit
        self.policy = policy or Policy()
        self.tracer = tracer or NOOP
        self.memory = memory

    def _loop_reason(self, sigs: list[str], consecutive_errors: int) -> str | None:
        if sigs and Counter(sigs)[sigs[-1]] >= self.repeat_limit:
            return "repeated identical tool call"
        if len(sigs) >= 4 and sigs[-1] == sigs[-3] and sigs[-2] == sigs[-4] and sigs[-1] != sigs[-2]:
            return "oscillating between two calls"
        if consecutive_errors >= self.error_limit:
            return "too many consecutive tool errors"
        return None

    def run(self, user_msg: str, history: list[dict] | None = None) -> AgentResult:
        system = self.system
        if self.memory:
            system += "\n\n" + self.memory.render(user_msg)
        messages = list(history or []) + [{"role": "user", "content": user_msg}]
        sigs: list[str] = []
        calls_log: list[dict] = []
        consecutive_errors, nudged, cost = 0, False, 0.0

        with self.tracer.span("agent.run", input_chars=len(user_msg)) as root:
            for step in range(1, self.max_steps + 1):
                with self.tracer.span("llm.call", step=step) as sp:
                    r = self.llm.complete(messages, system=system, model=self.model, tools=self.tools.specs(),
                                          cache_system=True, tag=f"agent-step-{step}")
                    cost += r.usage.cost
                    sp.set(model=r.usage.model, tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens,
                           cost_usd=round(r.usage.cost, 6), stop_reason=r.stop_reason)
                messages.append({"role": "assistant", "content": r.content})

                if not r.tool_calls:
                    root.set(steps=step, stop="done", cost_usd=round(cost, 6))
                    if self.memory:
                        self.memory.observe(user_msg, r.text)
                    return AgentResult(r.text, step, "done", calls_log, messages)

                results = []
                for tc in r.tool_calls:
                    sig = call_signature(tc.name, tc.input)
                    sigs.append(sig)
                    tool = self.tools.get(tc.name)
                    with self.tracer.span("tool.call", tool=tc.name, step=step) as ts:
                        if tool is None:
                            content, err = f"Unknown tool '{tc.name}'. Available: {list(self.tools.tools)}", True
                        else:
                            allowed, why = self.policy.check(tool, tc.input)
                            if not allowed:
                                content, err = f"Tool call blocked by policy: {why}. Ask the user to confirm instead.", True
                            else:
                                content, err = tool.run(tc.input)
                                if tool.reads_untrusted and not err:
                                    self.policy.mark_tainted(tc.name)
                                    ts.set(injection_score=injection_score(content))
                                    content = spotlight(content, tc.name)
                        ts.set(error=err, result_chars=len(content))
                    consecutive_errors = consecutive_errors + 1 if err else 0
                    calls_log.append({"step": step, "tool": tc.name, "input": tc.input, "error": err})
                    results.append({"type": "tool_result", "tool_use_id": tc.id, "content": content, "is_error": err})
                messages.append({"role": "user", "content": results})

                if cost > self.max_cost:
                    root.set(steps=step, stop="budget")
                    return AgentResult(self._fallback(calls_log), step, "budget", calls_log, messages)

                reason = self._loop_reason(sigs, consecutive_errors)
                if reason:
                    if nudged:
                        root.set(steps=step, stop="loop", loop_reason=reason)
                        return AgentResult(self._fallback(calls_log), step, "loop", calls_log, messages)
                    nudged = True
                    tried = sorted({c["tool"] + str(c["input"]) for c in calls_log})[-5:]
                    messages[-1]["content"].append({"type": "text", "text": (
                        f"[controller] Loop detected ({reason}). You already tried: {tried}. "
                        "Do not repeat these calls. Either use a different approach or answer now with what you know, "
                        "stating clearly what you could not find.")})

            root.set(steps=self.max_steps, stop="max_steps")
            return AgentResult(self._fallback(calls_log), self.max_steps, "max_steps", calls_log, messages)

    @staticmethod
    def _fallback(calls: list[dict]) -> str:
        return ("I couldn't complete this request automatically. I've logged what I tried "
                f"({len(calls)} tool calls) and a support colleague can pick it up.")
