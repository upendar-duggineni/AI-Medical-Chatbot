"""CDSCO banned-drug + Schedule H1 lookup.

`check(drug)` returns one of:
  - {"status": "banned_ingredient", "name": <matched>, ...}
  - {"status": "banned_fdc", "combination": <matched>, ...}
  - {"status": "schedule_h1", "name": <matched>}
  - {"status": "ok"}

This runs inside the drug router. When the status isn't ok, the chat pipeline
annotates the response with a refusal or warning side-channel.
"""
from __future__ import annotations

import re
from typing import Any

from .data_loader import banned_drugs


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def check(drug: str) -> dict[str, Any]:
    name = (drug or "").strip().lower()
    if not name:
        return {"status": "ok"}
    data = banned_drugs()
    if not data:
        return {"status": "ok"}
    query_tokens = _tokenize(name)

    for ingredient in data.get("banned_ingredients") or []:
        if not ingredient:
            continue
        ing_tokens = _tokenize(ingredient)
        if ing_tokens and ing_tokens.issubset(query_tokens):
            return {
                "status": "banned_ingredient",
                "name": ingredient,
                "source": data.get("source", ""),
            }

    for fdc in data.get("banned_fdcs") or []:
        combo = fdc.get("combination", "")
        combo_tokens = _tokenize(combo)
        # Treat it as a match when every meaningful token of the combo is in the query.
        if combo_tokens and combo_tokens.issubset(query_tokens):
            return {
                "status": "banned_fdc",
                "combination": combo,
                "prohibited_year": fdc.get("prohibited_year"),
                "notes": fdc.get("notes"),
                "source": data.get("source", ""),
            }

    for entry in data.get("controlled_schedule_h1") or []:
        entry_tokens = _tokenize(entry)
        if entry_tokens and entry_tokens.issubset(query_tokens):
            return {
                "status": "schedule_h1",
                "name": entry,
                "source": data.get("source", ""),
            }

    return {"status": "ok"}
