"""Load the static India JSON files once per process."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "india"


def _load(name: str) -> dict:
    path = DATA_DIR / name
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@lru_cache(maxsize=1)
def emergency_numbers() -> dict:
    return _load("emergency_numbers.json")


@lru_cache(maxsize=1)
def banned_drugs() -> dict:
    return _load("banned_drugs.json")


@lru_cache(maxsize=1)
def vaccination_schedule() -> dict:
    return _load("vaccination_schedule.json")


@lru_cache(maxsize=1)
def nhp_conditions() -> dict:
    return _load("nhp_conditions.json")


@lru_cache(maxsize=1)
def icmr_guidelines() -> dict:
    return _load("icmr_guidelines.json")
