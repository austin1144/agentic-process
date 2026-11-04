"""Versioned prompts with canary rollout and instant rollback (Q24).

Principle: a prompt is a deployable artifact, like model weights. So:
- Immutable versions identified by content hash; never edit in place.
- Aliases ("prod", "canary") are pointers. Rollback = move the pointer back. No redeploy.
- Canary: route a % of traffic (sticky by user id hash) to the new version.
- Guardrails: compare canary vs prod on live metrics (judge pass rate, thumbs-down,
  escalation rate, JSON failure rate, cost); auto-rollback if a threshold is breached.
- Every response logs the prompt version (and model id) so incidents are traceable,
  and caches are scoped by version (see semantic_cache.scope).
In Azure you'd back this with a blob/Cosmos table or App Configuration feature flags,
and run the offline eval suite as a CI gate before the alias can move.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field


@dataclass
class PromptVersion:
    name: str
    version: str
    template: str
    model: str
    created: float = field(default_factory=time.time)
    note: str = ""


class PromptRegistry:
    def __init__(self, path: str | None = None):
        self.versions: dict[str, dict[str, PromptVersion]] = {}
        self.aliases: dict[str, dict[str, str]] = {}
        self.canary_pct: dict[str, float] = {}
        self.audit: list[dict] = []
        self.path = path

    def register(self, name: str, template: str, model: str, note: str = "") -> str:
        v = hashlib.sha256(f"{template}|{model}".encode()).hexdigest()[:10]
        self.versions.setdefault(name, {})[v] = PromptVersion(name, v, template, model, note=note)
        self._log("register", name, v)
        return v

    def set_alias(self, name: str, alias: str, version: str) -> None:
        if version not in self.versions.get(name, {}):
            raise KeyError(version)
        prev = self.aliases.setdefault(name, {}).get(alias)
        self.aliases[name][alias] = version
        self._log("alias", name, version, alias=alias, previous=prev)

    def start_canary(self, name: str, version: str, pct: float) -> None:
        self.set_alias(name, "canary", version)
        self.canary_pct[name] = pct

    def resolve(self, name: str, user_id: str = "") -> PromptVersion:
        a = self.aliases[name]
        pct = self.canary_pct.get(name, 0.0)
        if "canary" in a and pct > 0 and user_id:
            bucket = int(hashlib.md5(f"{name}:{user_id}".encode()).hexdigest(), 16) % 100
            if bucket < pct * 100:
                return self.versions[name][a["canary"]]
        return self.versions[name][a["prod"]]

    def promote(self, name: str) -> None:
        self.set_alias(name, "prod", self.aliases[name]["canary"])
        self.canary_pct[name] = 0.0

    def rollback(self, name: str, reason: str = "") -> str:
        """Kill the canary, and if prod itself changed recently, point prod at its previous version."""
        self.canary_pct[name] = 0.0
        history = [e for e in self.audit if e["event"] == "alias" and e["name"] == name and e["alias"] == "prod"]
        if history and history[-1]["previous"]:
            prev = history[-1]["previous"]
            self.aliases[name]["prod"] = prev
            self._log("rollback", name, prev, reason=reason)
            return prev
        self._log("rollback", name, self.aliases[name]["prod"], reason=reason + " (canary stopped)")
        return self.aliases[name]["prod"]

    def guard(self, name: str, prod_metric: float, canary_metric: float, max_drop: float = 0.03, min_samples: int = 200,
              samples: int = 0) -> str:
        """Call periodically with e.g. judge pass rates. Returns 'wait' | 'rollback' | 'ok'."""
        if samples < min_samples:
            return "wait"
        if canary_metric < prod_metric - max_drop:
            self.rollback(name, f"canary {canary_metric:.3f} < prod {prod_metric:.3f} - {max_drop}")
            return "rollback"
        return "ok"

    def _log(self, event: str, name: str, version: str, **kw) -> None:
        e = {"t": time.time(), "event": event, "name": name, "version": version, **kw}
        self.audit.append(e)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(e) + "\n")

    def dump(self) -> dict:
        return {"aliases": self.aliases, "versions": {n: {v: asdict(p) for v, p in vs.items()} for n, vs in self.versions.items()}}
