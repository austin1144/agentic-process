"""Chunking strategies (Q3). The interview point: chunking is a retrieval-quality
decision, not a preprocessing detail. Pick boundaries that match how the answer is
structured in the source.

- fixed:      N words with overlap. Baseline. Splits clauses mid-sentence.
- recursive:  split on paragraph, then sentence, then words until under budget.
- clause:     legal-aware. One chunk per numbered clause, prefixed with its section
              heading ("contextual header") so "4.1 ... minimum fee" still carries
              "FEES AND PAYMENT" context. Parent-section id kept for small-to-big retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..data import Document


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def fixed(doc: Document, size: int = 60, overlap: int = 15) -> list[Chunk]:
    words = doc.text.split()
    step = max(1, size - overlap)
    out = []
    for i, start in enumerate(range(0, max(1, len(words)), step)):
        piece = words[start : start + size]
        if not piece:
            break
        out.append(Chunk(f"{doc.id}#f{i}", doc.id, " ".join(piece), {"title": doc.title, "type": doc.type}))
        if start + size >= len(words):
            break
    return out


def recursive(doc: Document, max_words: int = 80) -> list[Chunk]:
    def split(text: str, seps: list[str]) -> list[str]:
        if len(text.split()) <= max_words or not seps:
            return [text]
        sep, rest = seps[0], seps[1:]
        parts, buf = [], ""
        for p in text.split(sep):
            cand = (buf + sep + p) if buf else p
            if len(cand.split()) <= max_words:
                buf = cand
            else:
                if buf:
                    parts.append(buf)
                buf = p
        if buf:
            parts.append(buf)
        return [q for part in parts for q in split(part, rest)]

    pieces = [p.strip() for p in split(doc.text, ["\n\n", "\n", ". ", " "]) if p.strip()]
    return [Chunk(f"{doc.id}#r{i}", doc.id, p, {"title": doc.title, "type": doc.type}) for i, p in enumerate(pieces)]


_SECTION = re.compile(r"^(\d+)\.\s+([A-Z][A-Z \-&]+)$")
_CLAUSE = re.compile(r"^(\d+\.\d+)\s+(.*)$")


def clause_aware(doc: Document) -> list[Chunk]:
    """One chunk per clause, with section header prepended. Falls back to recursive for non-legal docs."""
    if doc.type != "contract":
        return recursive(doc)
    out: list[Chunk] = []
    section_no, section_title = "", ""
    for line in doc.text.splitlines():
        line = line.strip()
        if m := _SECTION.match(line):
            section_no, section_title = m.group(1), m.group(2).title()
        elif m := _CLAUSE.match(line):
            clause_id, body = m.groups()
            text = f"[{doc.title} > {section_no}. {section_title} > {clause_id}] {body}"
            out.append(Chunk(f"{doc.id}#{clause_id}", doc.id, text,
                             {"title": doc.title, "type": doc.type, "section": section_no, "clause": clause_id,
                              "parent": f"{doc.id}#s{section_no}"}))
    return out


STRATEGIES = {"fixed": fixed, "recursive": recursive, "clause": clause_aware}


def chunk_corpus(docs: list[Document], strategy: str = "clause", **kw) -> list[Chunk]:
    fn = STRATEGIES[strategy]
    return [c for d in docs for c in fn(d, **kw)]
