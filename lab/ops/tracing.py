"""Minimal tracer (Q23). Spans with parent ids, attributes, timing, exported as JSONL.

Same data model as OpenTelemetry (trace_id, span_id, parent_id, name, attrs, start/end),
so moving to OTel is a swap: replace `Tracer.span` with `otel_tracer.start_as_current_span`
and export to Azure Monitor / Application Insights, Langfuse, Phoenix, or Grafana Tempo.
Follow the OTel GenAI semantic conventions for attribute names (gen_ai.request.model,
gen_ai.usage.input_tokens, ...) so dashboards work across vendors.

What to record per span in a multi-agent workflow:
  agent name, step number, model, prompt version, input/output tokens, cost, latency,
  tool name + args hash + result size + error flag, and handoffs between agents.
Do NOT log raw PII: redact before export (see lab/security/pii.py).
"""
from __future__ import annotations

import contextvars
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("span", default=None)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start: float
    end: float | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    def set(self, **kw: Any) -> None:
        self.attrs.update(kw)

    @property
    def duration_ms(self) -> float:
        return ((self.end or time.time()) - self.start) * 1000


class Tracer:
    def __init__(self, path: str | None = None):
        self.spans: list[Span] = []
        self.path = path

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        parent = _current.get()
        s = Span(name, parent.trace_id if parent else uuid.uuid4().hex[:16], uuid.uuid4().hex[:8],
                 parent.span_id if parent else None, time.time(), attrs=dict(attrs))
        token = _current.set(s)
        try:
            yield s
        except Exception as e:
            s.status = f"error: {type(e).__name__}: {e}"
            raise
        finally:
            s.end = time.time()
            _current.reset(token)
            self.spans.append(s)
            if self.path:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(json.dumps(asdict(s), default=str) + "\n")

    def tree(self) -> str:
        """Pretty-print the span tree for the most recent trace."""
        if not self.spans:
            return "(no spans)"
        tid = self.spans[-1].trace_id
        spans = [s for s in self.spans if s.trace_id == tid]
        kids: dict[str | None, list[Span]] = {}
        for s in spans:
            kids.setdefault(s.parent_id, []).append(s)
        lines: list[str] = []

        def walk(pid: str | None, depth: int) -> None:
            for s in sorted(kids.get(pid, []), key=lambda x: x.start):
                keys = ("model", "tool", "tokens_in", "tokens_out", "cost_usd", "error")
                brief = {k: v for k, v in s.attrs.items() if k in keys}
                lines.append(f"{'  ' * depth}- {s.name} {s.duration_ms:.0f}ms {brief} {'' if s.status == 'ok' else s.status}")
                walk(s.span_id, depth + 1)

        walk(None, 0)
        return "\n".join(lines)


NOOP = Tracer()
