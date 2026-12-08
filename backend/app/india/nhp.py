"""NHP India condition lookup.

Curated static source (``data/india/nhp_conditions.json``). Token-overlap
search returns RAG-shaped hits so the graph pipeline can treat NHP results
the same way as MedlinePlus or WHO hits.
"""
from __future__ import annotations

import re
from typing import Any

from .data_loader import nhp_conditions

_WORD = re.compile(r"[a-z0-9]+")

# Common filler we strip before scoring overlap so a long user question
# doesn't weight generic words over the actual topic.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "about", "is", "are", "was", "were", "be", "been",
        "my", "your", "his", "her", "their", "our", "me", "you",
        "i", "we", "they", "he", "she", "it", "that", "this",
        "what", "when", "where", "which", "who", "how", "why",
        "do", "does", "did", "have", "has", "had",
        "can", "could", "should", "would", "may", "might", "will",
        "india", "indian", "please", "tell",
    }
)


def _tokens(text: str) -> set[str]:
    tokens = _WORD.findall((text or "").lower())
    return {t for t in tokens if t and t not in _STOPWORDS}


def _as_hit(entry: dict, score: float) -> dict:
    """Shape an NHP entry into a RAG-style hit."""
    text_parts: list[str] = []
    if entry.get("summary"):
        text_parts.append(str(entry["summary"]))
    facts = entry.get("key_facts") or []
    if facts:
        text_parts.append("Key facts:\n- " + "\n- ".join(str(f) for f in facts))
    text = "\n\n".join(text_parts).strip()
    return {
        "chunk": {
            "title": entry.get("name", "NHP condition"),
            "url": entry.get("nhp_url") or "https://www.nhp.gov.in/",
            "text": text,
            "source": "nhp-india",
            "also_called": list(entry.get("aliases") or []),
        },
        "score": score,
        "coverage": 1.0,
        "retrieval_methods": ["nhp-india"],
    }


def search(query: str, k: int = 3) -> list[dict]:
    """Return up to ``k`` hits whose aliases/name overlap the query.

    Score is the size of the token overlap plus small boosts when the
    condition's canonical name or one of its aliases is a substring of
    the query text.
    """
    q = (query or "").strip()
    if not q or k <= 0:
        return []
    q_tokens = _tokens(q)
    if not q_tokens:
        return []

    data: dict[str, Any] = nhp_conditions() or {}
    entries = data.get("conditions") or []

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
