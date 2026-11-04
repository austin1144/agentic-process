"""Thin, instrumented wrapper around the Anthropic Messages API.

Why wrap at all? Every production question (cost, latency, tracing, rollback,
routing) needs one choke point where each call is measured. This is it.

- Ledger: every call records tokens, cache hits, latency, TTFT and $ cost (Q6, Q7).
- Prompt caching: `cache_system=True` marks the system prompt as a cache breakpoint (Q6, Q7).
- Structured output: `json_schema=` uses native `output_config` constrained decoding (Q13).
- Streaming: `stream()` yields text deltas and records time-to-first-token (Q7, Q22).
- MockLLM: deterministic scripted responses so tests run without an API key.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Protocol

from .config import price_of, settings


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    latency_s: float = 0.0
    ttft_s: float | None = None
    tag: str = ""

    @property
    def cost(self) -> float:
        return price_of(self.model, self.input_tokens, self.output_tokens, self.cache_read, self.cache_write)


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    content: list[dict[str, Any]]  # assistant content blocks, ready to append to history

    def json(self) -> Any:
        return json.loads(self.text)


@dataclass
class Ledger:
    calls: list[Usage] = field(default_factory=list)

    def add(self, u: Usage) -> None:
        self.calls.append(u)

    def summary(self) -> dict[str, Any]:
        by_model: dict[str, dict[str, float]] = {}
        for u in self.calls:
            m = by_model.setdefault(u.model, {"calls": 0, "in": 0, "out": 0, "cache_read": 0, "cost": 0.0})
            m["calls"] += 1
            m["in"] += u.input_tokens
            m["out"] += u.output_tokens
            m["cache_read"] += u.cache_read
            m["cost"] += u.cost
        total = sum(u.cost for u in self.calls)
        lat = sorted(u.latency_s for u in self.calls) or [0.0]
        return {
            "calls": len(self.calls),
            "total_cost_usd": round(total, 6),
            "p50_latency_s": round(lat[len(lat) // 2], 3),
            "p95_latency_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3),
            "by_model": by_model,
        }

    def reset(self) -> None:
        self.calls.clear()


class LLM(Protocol):
    ledger: Ledger

    def complete(self, messages: list[dict], **kw: Any) -> LLMResponse: ...
    def stream(self, messages: list[dict], **kw: Any) -> Iterator[str]: ...


def _blocks_to_dicts(content: Any) -> list[dict[str, Any]]:
    out = []
    for b in content:
        if b.type == "text":
            out.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return out


class ClaudeLLM:
    """Real client. Needs ANTHROPIC_API_KEY in the environment."""

    def __init__(self, default_model: str | None = None, ledger: Ledger | None = None):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=3)  # SDK retries 429/5xx with backoff
        self.default_model = default_model or settings.cheap_model
        self.ledger = ledger or Ledger()

    def _build(self, messages, system, model, tools, tool_choice, json_schema, max_tokens, temperature, cache_system):
        kw: dict[str, Any] = {
            "model": model or self.default_model,
            "max_tokens": max_tokens or settings.max_tokens,
            "messages": messages,
        }
        if temperature is not None:
            kw["temperature"] = temperature
        if system:
            if cache_system:
                # Cache breakpoint: everything up to and including this block is cached.
                # Put STABLE content first (instructions, tool defs, few-shots), volatile content last.
                kw["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            else:
                kw["system"] = system
        if tools:
            kw["tools"] = tools
        if tool_choice:
            kw["tool_choice"] = tool_choice
        if json_schema:
            kw["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
        return kw

    def complete(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        model: str | None = None,
        tools: list[dict] | None = None,
        tool_choice: dict | None = None,
        json_schema: dict | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cache_system: bool = False,
        tag: str = "",
    ) -> LLMResponse:
        kw = self._build(messages, system, model, tools, tool_choice, json_schema, max_tokens, temperature, cache_system)
        t0 = time.perf_counter()
        r = self.client.messages.create(**kw)
        dt = time.perf_counter() - t0
        u = Usage(
            model=kw["model"],
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            cache_read=getattr(r.usage, "cache_read_input_tokens", 0) or 0,
            cache_write=getattr(r.usage, "cache_creation_input_tokens", 0) or 0,
            latency_s=dt,
            tag=tag,
        )
        self.ledger.add(u)
        content = _blocks_to_dicts(r.content)
        text = "".join(b["text"] for b in content if b["type"] == "text")
        calls = [ToolCall(b["id"], b["name"], b["input"]) for b in content if b["type"] == "tool_use"]
        return LLMResponse(text=text, tool_calls=calls, stop_reason=r.stop_reason, usage=u, content=content)

    def stream(self, messages: list[dict], *, tag: str = "", **kw: Any) -> Iterator[str]:
        built = self._build(
            messages,
            kw.get("system"),
            kw.get("model"),
            None,
            None,
            None,
            kw.get("max_tokens"),
            kw.get("temperature"),
            kw.get("cache_system", False),
        )
        t0 = time.perf_counter()
        ttft = None
        with self.client.messages.stream(**built) as s:
            for delta in s.text_stream:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                yield delta
            final = s.get_final_message()
        self.ledger.add(
            Usage(
                model=built["model"],
                input_tokens=final.usage.input_tokens,
                output_tokens=final.usage.output_tokens,
                cache_read=getattr(final.usage, "cache_read_input_tokens", 0) or 0,
                cache_write=getattr(final.usage, "cache_creation_input_tokens", 0) or 0,
                latency_s=time.perf_counter() - t0,
                ttft_s=ttft,
                tag=tag,
            )
        )


# --------------------------------------------------------------------------- mock

Responder = Callable[[list[dict], dict[str, Any]], "LLMResponse | str | dict"]


class MockLLM:
    """Scripted LLM for tests and offline runs.

    Pass a list of responses (consumed in order) or a callable(messages, kwargs).
    A response can be: a str (text), a dict {"tool": name, "input": {...}} (tool call),
    or a full LLMResponse.
    """

    def __init__(self, script: list[Any] | Responder, model: str = "mock"):
        self.script = script
        self.model = model
        self.ledger = Ledger()
        self.calls: list[dict[str, Any]] = []
        self._i = 0

    def _next(self, messages, kw):
        if callable(self.script):
            return self.script(messages, kw)
        item = self.script[min(self._i, len(self.script) - 1)]
        self._i += 1
        return item

    def complete(self, messages: list[dict], **kw: Any) -> LLMResponse:
        self.calls.append({"messages": messages, **kw})
        item = self._next(messages, kw)
        u = Usage(model=kw.get("model") or self.model, input_tokens=10, output_tokens=5, tag=kw.get("tag", ""))
        self.ledger.add(u)
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, dict) and "tool" in item:
            tc = ToolCall(id=f"tu_{self._i}", name=item["tool"], input=item.get("input", {}))
            content = [{"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input}]
            return LLMResponse("", [tc], "tool_use", u, content)
        text = item if isinstance(item, str) else json.dumps(item)
        return LLMResponse(text, [], "end_turn", u, [{"type": "text", "text": text}])

    def stream(self, messages: list[dict], **kw: Any) -> Iterator[str]:
        r = self.complete(messages, **kw)
        for word in r.text.split(" "):
            yield word + " "


def get_llm(offline: bool = False, **kw: Any) -> LLM:
    """Return a real client, or a MockLLM echo if offline / no key."""
    import os

    if offline or not os.getenv("ANTHROPIC_API_KEY"):
        return MockLLM(lambda m, k: "[offline mock] set ANTHROPIC_API_KEY to use Claude.")
    return ClaudeLLM(**kw)
