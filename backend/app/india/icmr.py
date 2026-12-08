"""ICMR guidelines lookup.

Curated static source (``data/india/icmr_guidelines.json``). Token-overlap
search returns RAG-shaped hits that the graph pipeline merges with NHP /
MedlinePlus results when India context is detected.
"""
from __future__ import annotations

from typing import Any

from .data_loader import icmr_guidelines
from .nhp import _STOPWORDS, _WORD, _tokens  # share tokenizer + stopword set


def _as_hit(entry: dict, score: float) -> dict:
    """Shape an ICMR guideline entry into a RAG-style hit."""
    text_parts: list[str] = []
    if entry.get("summary"):
        text_parts.append(str(entry["summary"]))
    facts = entry.get("key_facts") or []
    if facts:
        text_parts.append("Key facts:\n- " + "\n- ".join(str(f) for f in facts))
    text = "\n\n".join(text_parts).strip()
    return {
        "chunk": {
            "title": entry.get("name", "ICMR guideline"),
            "url": entry.get("icmr_url") or "https://www.icmr.gov.in/",
            "text": text,
            "source": "icmr",
            "also_called": list(entry.get("aliases") or []),
        },
        "score": score,
        "coverage": 1.0,
        "retrieval_methods": ["icmr"],
    }


def search(query: str, k: int = 3) -> list[dict]:
    """Return up to ``k`` hits whose name/aliases/tags overlap the query."""
    q = (query or "").strip()
    if not q or k <= 0:
        return []
    q_tokens = _tokens(q)
    if not q_tokens:
        return []

    data: dict[str, Any] = icmr_guidelines() or {}
    entries = data.get("guidelines") or []

    scored: list[tuple[float, dict]] = []
    q_lower = q.lower()

    for entry in entries:
        hay_tokens: set[str] = set()
        hay_tokens.update(_tokens(entry.get("name", "")))
        for alias in entry.get("aliases") or []:
            hay_tokens.update(_tokens(alias))
        for tag in entry.get("tags") or []:
            hay_tokens.update(_tokens(tag))

        overlap = len(q_tokens & hay_tokens)
        if overlap == 0:
            continue

        score = float(overlap)
        name_lower = str(entry.get("name", "")).lower()
        if name_lower and name_lower in q_lower:
            score += 2.0
        for alias in entry.get("aliases") or []:
            if alias and alias.lower() in q_lower:
                score += 1.5
                break

        scored.append((score, entry))

    scored.sort(key=lambda s: s[0], reverse=True)
    best_score = scored[0][0] if scored else 0.0
    return [_as_hit(entry, score / max(best_score, 1.0)) for score, entry in scored[:k]]
