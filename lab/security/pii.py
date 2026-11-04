"""Redact PII before it hits the model (Q18).

Approach: detect -> replace with typed, reversible placeholders -> call model -> restore
placeholders in the output for the authorised user only. The model still sees structure
("<EMAIL_1> asked about <VIN_1>") so answers stay useful.

Detection layers:
- Regex for structured identifiers (email, phone, IBAN, Belgian national number, plates, VIN).
  High precision, cheap, deterministic. Validate with checksums where they exist (IBAN mod-97).
- NER for names/addresses (Microsoft Presidio, spaCy, or Azure AI Language PII detection,
  which supports Dutch/French). Names are the hard part, regex can't do them.
- Allow-list domain terms that look like PII but aren't (lot numbers, model names).

Decisions to defend: is a VIN PII? (Under GDPR it can be, when linkable to a person.)
Do you redact or pseudonymise? Where does the vault live, and who can de-tokenise?
Logs and traces must store the redacted version only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS: dict[str, str] = {
    "EMAIL": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "IBAN": r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b",
    "BE_NATIONAL_ID": r"\b\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}\b",
    "PHONE": r"(?<!\w)\+?\d{2,3}[ .]?\(?\d{1,3}\)?(?:[ .]?\d{2,3}){3,4}(?!\w)",
    "VIN": r"\b[A-HJ-NPR-Z0-9]{17}\b",
    "BE_PLATE": r"\b[12]-[A-Z]{3}-\d{3}\b",
}
ORDER = ["EMAIL", "IBAN", "BE_NATIONAL_ID", "VIN", "BE_PLATE", "PHONE"]


def iban_valid(s: str) -> bool:
    s = s.replace(" ", "")
    r = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in r)
    return int(num) % 97 == 1


@dataclass
class Redactor:
    names: list[str] = field(default_factory=list)  # plug in NER output here
    vault: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def _token(self, kind: str, value: str) -> str:
        for tok, v in self.vault.items():
            if v == value:
                return tok  # same value -> same placeholder (consistency across the conversation)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        tok = f"<{kind}_{self.counts[kind]}>"
        self.vault[tok] = value
        return tok

    def redact(self, text: str) -> str:
        for kind in ORDER:
            def sub(m: re.Match, kind: str = kind) -> str:
                v = m.group(0)
                if kind == "IBAN" and not iban_valid(v):
                    return v
                return self._token(kind, v)
            text = re.sub(PATTERNS[kind], sub, text)
        for name in sorted(self.names, key=len, reverse=True):
            text = re.sub(re.escape(name), lambda m: self._token("PERSON", m.group(0)), text)
        return text

    def restore(self, text: str) -> str:
        for tok, v in self.vault.items():
            text = text.replace(tok, v)
        return text


def redact_call(llm, redactor: Redactor, prompt: str, **kw) -> tuple[str, str]:
    """Returns (restored_answer, what_the_model_saw)."""
    safe = redactor.redact(prompt)
    r = llm.complete([{"role": "user", "content": safe +
                       "\n\nPlaceholders like <EMAIL_1> stand for redacted values; keep them verbatim in your answer."}],
                     tag="pii", **kw)
    return redactor.restore(r.text), safe
