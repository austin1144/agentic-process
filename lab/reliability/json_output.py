"""Make LLM output always valid JSON (Q13).

Three tiers. Know when each is the right answer:

1. Constrained decoding (native structured outputs, `output_config.format = json_schema`):
   the decoder can only emit tokens that keep the output schema-valid. Syntax errors go
   to ~zero. Use this by default when the provider supports it.
2. Forced tool call: define one tool whose input_schema is your schema and set
   tool_choice={"type":"tool","name":...}. Works on older stacks; add `strict: True`.
3. Parse -> validate -> repair loop: for providers/models without constraints. Extract the
   JSON, validate with Pydantic, and on failure send the validation error back for ONE
   repair attempt. Track the repair rate as a metric.

"Valid JSON" is not "correct JSON". Schema-valid output can still have wrong values, so
add semantic validators (ranges, enums, cross-field rules) and evals on field accuracy.
Also: `max_tokens` truncation is the #1 cause of broken JSON in practice. Check
stop_reason == "max_tokens".
"""
from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def schema_for(model: type[BaseModel]) -> dict:
    from ..agents.tools import _strict

    return _strict(model.model_json_schema())


def native(llm, prompt: str, model_cls: type[T], **kw) -> T:
    r = llm.complete([{"role": "user", "content": prompt}], json_schema=schema_for(model_cls), tag="json-native", **kw)
    if r.stop_reason == "max_tokens":
        raise ValueError("Truncated output: raise max_tokens or shrink the schema.")
    return model_cls.model_validate_json(r.text)


def via_tool(llm, prompt: str, model_cls: type[T], **kw) -> T:
    tool = {"name": "emit", "description": "Return the structured result.", "input_schema": schema_for(model_cls), "strict": True}
    r = llm.complete([{"role": "user", "content": prompt}], tools=[tool], tool_choice={"type": "tool", "name": "emit"},
                     tag="json-tool", **kw)
    return model_cls.model_validate(r.tool_calls[0].input)


def extract_json(text: str) -> str:
    """Pull the first JSON object/array out of chatty output or ```json fences."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValueError("no JSON found")
    depth, in_str, esc = 0, False, False
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("unbalanced JSON")


def with_repair(llm, prompt: str, model_cls: type[T], max_repairs: int = 1, **kw) -> tuple[T, int]:
    """Returns (object, repairs_used)."""
    schema = json.dumps(schema_for(model_cls))
    messages = [{"role": "user", "content": f"{prompt}\n\nReturn ONLY JSON matching this schema:\n{schema}"}]
    last_err = ""
    for attempt in range(max_repairs + 1):
        r = llm.complete(messages, tag=f"json-repair-{attempt}", **kw)
        try:
            return model_cls.model_validate_json(extract_json(r.text)), attempt
        except (ValueError, ValidationError) as e:
            last_err = str(e)[:500]
            messages += [{"role": "assistant", "content": r.text},
                         {"role": "user", "content": f"That was invalid: {last_err}\nReturn corrected JSON only."}]
    raise ValueError(f"JSON still invalid after {max_repairs} repairs: {last_err}")
