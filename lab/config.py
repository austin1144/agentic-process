"""Central config. Override anything via environment variables or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# USD per million tokens. Check https://platform.claude.com/docs/en/about-claude/pricing
# and update; these drive every cost number the labs print.
PRICES: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00},
    "claude-opus-5-5": {"in": 4.00, "out": 20.00},
}
# Prompt caching multipliers relative to base input price.
CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.10


@dataclass
class Settings:
    cheap_model: str = field(default_factory=lambda: os.getenv("CHEAP_MODEL", "claude-haiku-5-5"))
    smart_model: str = field(default_factory=lambda: os.getenv("SMART_MODEL", "claude-sonnet-5-5"))
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "claude-sonnet-5-5"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "1024"))
    trace_dir: str = os.getenv("TRACE_DIR", "traces")


settings = Settings()


def price_of(model: str, in_tok: int, out_tok: int, cache_read: int = 0, cache_write: int = 0) -> float:
    p = PRICES.get(model, {"in": 0.0, "out": 0.0})
    return (
        in_tok * p["in"]
        + out_tok * p["out"]
        + cache_read * p["in"] * CACHE_READ_MULT
        + cache_write * p["in"] * CACHE_WRITE_MULT
    ) / 1_000_000
