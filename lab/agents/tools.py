"""Tool registry (Q10, Q17).

Reliability comes mostly from the tool layer, not the prompt:
- Pydantic models -> JSON Schema with `strict: True` so arguments are always schema-valid.
- Clear names and descriptions that say WHEN to use the tool and what it returns.
- Validate again server-side (never trust model-generated args), with timeouts.
- Errors are returned to the model as tool_result with is_error=True and an actionable
  message, so it can self-correct instead of crashing the loop.
- Each tool declares `side_effect` and `reads_untrusted` so the agent can enforce
  permissions (Q17): write tools need confirmation; after reading untrusted content,
  side-effecting tools are blocked or require approval.
- Idempotency keys on write tools so retries don't double-create tickets.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError


def _strict(schema: dict) -> dict:
    """Make a pydantic JSON schema acceptable for strict tool use."""
    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("title", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node.setdefault("required", list(node.get("properties", {}).keys()))
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
        return node
    return fix(schema)


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[..., Any]
    side_effect: bool = False      # writes / sends / pays
    reads_untrusted: bool = False  # returns content an attacker could control (web, email, docs)
    timeout_s: float = 10.0

    def spec(self, strict: bool = True) -> dict:
        s = {"name": self.name, "description": self.description, "input_schema": _strict(self.args.model_json_schema())}
        if strict:
            s["strict"] = True
        return s

    def run(self, raw_args: dict) -> tuple[str, bool]:
        """Returns (content, is_error). Never raises."""
        try:
            args = self.args.model_validate(raw_args)
        except ValidationError as e:
            return f"Invalid arguments for {self.name}: {e.errors()[:3]}. Fix the arguments and retry.", True
        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self.fn, **args.model_dump())
            try:
                out = fut.result(timeout=self.timeout_s)
            except cf.TimeoutError:
                return f"{self.name} timed out after {self.timeout_s}s. Try a narrower request or a different tool.", True
            except Exception as e:  # tool bug or downstream failure
                return f"{self.name} failed: {type(e).__name__}: {e}", True
        return (out if isinstance(out, str) else json.dumps(out, default=str)), False


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def specs(self, strict: bool = True) -> list[dict]:
        return [t.spec(strict) for t in self.tools.values()]

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)


def call_signature(name: str, args: dict) -> str:
    return hashlib.md5(f"{name}:{json.dumps(args, sort_keys=True)}".encode()).hexdigest()
