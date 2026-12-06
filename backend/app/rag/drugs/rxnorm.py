"""RxNorm drug-name normalization with on-disk cache.

- ``normalize(name)`` returns a RxNormResult dataclass with the canonical
  ingredient, the RxCUI, known brand names and synonyms.
- Results are cached under ``DRUG_CACHE_DIR/rxnorm/<slug>.json`` for 30 days.
- When the exact-term endpoint returns no match, we fall back to
  ``/approximateTerm.json`` so misspellings and local brand names still resolve.

All HTTP calls use httpx and respect a short timeout. Callers that need
async behaviour should use ``normalize_async``; the synchronous wrapper is
useful inside tests and ingest scripts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.core.config import get_settings

logger = logging.getLogger("rag.drugs.rxnorm")

CACHE_TTL_SECONDS = 30 * 24 * 3600
HTTP_TIMEOUT = 10.0
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}


@dataclass
class RxNormResult:
    query: str
    rxcui: str | None
    ingredient: str | None
    brand_names: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    source: str = "exact"  # or "approximate" | "cache" | "miss"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cache_root() -> Path:
    settings = get_settings()
    root = Path(settings.drug_cache_dir) / "rxnorm"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "empty"
    digest = hashlib.sha1(name.lower().encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:40]}-{digest}"


def _read_cache(name: str) -> RxNormResult | None:
    path = _cache_root() / f"{_slug(name)}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    saved_at = float(payload.get("_saved_at", 0))
    if time.time() - saved_at > CACHE_TTL_SECONDS:
        return None
    payload.pop("_saved_at", None)
    payload["source"] = "cache"
    return RxNormResult(**payload)


def _write_cache(result: RxNormResult) -> None:
    path = _cache_root() / f"{_slug(result.query)}.json"
    payload = result.to_dict()
    payload["_saved_at"] = time.time()
    try:
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        logger.debug("Could not write RxNorm cache at %s", path)


def _url(path: str) -> str:
    base = get_settings().rxnorm_base_url.rstrip("/")
    return f"{base}/{path.lstrip('/')}"


def _extract_brands_and_synonyms(
    client: httpx.Client, rxcui: str
) -> tuple[list[str], list[str]]:
    """Fetch related brand/synonym names for an RxCUI."""
    brand_names: list[str] = []
    synonyms: list[str] = []
    try:
        r = client.get(_url(f"rxcui/{rxcui}/related.json"), params={"tty": "BN+SY"})
        if r.is_success:
            groups = ((r.json() or {}).get("relatedGroup") or {}).get("conceptGroup") or []
            for grp in groups:
                tty = grp.get("tty")
                props = grp.get("conceptProperties") or []
                for p in props:
                    name = (p.get("name") or "").strip()
                    if not name:
                        continue
                    if tty == "BN" and name not in brand_names:
                        brand_names.append(name)
                    elif tty == "SY" and name not in synonyms:
                        synonyms.append(name)
    except Exception as exc:  # defensive: brand lookup is best-effort
        logger.debug("brand/synonym fetch failed for %s: %s", rxcui, exc)
    return brand_names[:20], synonyms[:20]


def _resolve_ingredient(client: httpx.Client, rxcui: str) -> str | None:
    """Return the ingredient name (TTY=IN) for an RxCUI."""
    try:
        r = client.get(_url(f"rxcui/{rxcui}/related.json"), params={"tty": "IN"})
        if r.is_success:
            groups = ((r.json() or {}).get("relatedGroup") or {}).get("conceptGroup") or []
            for grp in groups:
                for p in grp.get("conceptProperties") or []:
                    name = (p.get("name") or "").strip()
                    if name:
                        return name
    except Exception as exc:
        logger.debug("ingredient fetch failed for %s: %s", rxcui, exc)
    return None


def _exact_lookup(client: httpx.Client, name: str) -> tuple[str | None, str | None]:
    """Return (rxcui, canonical_name) using the exact RxCUI endpoint."""
    r = client.get(_url("rxcui.json"), params={"name": name})
    if not r.is_success:
        return None, None
    group = (r.json() or {}).get("idGroup") or {}
    ids = group.get("rxnormId") or []
    return (ids[0] if ids else None), (group.get("name") or name)


def _approximate_lookup(
    client: httpx.Client, name: str
) -> tuple[str | None, str | None]:
    r = client.get(_url("approximateTerm.json"), params={"term": name, "maxEntries": 1})
    if not r.is_success:
        return None, None
    candidates = ((r.json() or {}).get("approximateGroup") or {}).get("candidate") or []
    if not candidates:
        return None, None
    cand = candidates[0]
    return cand.get("rxcui"), cand.get("name")


def normalize(name: str, *, client: httpx.Client | None = None) -> RxNormResult:
    """Normalize a drug name synchronously.

    If ``client`` is supplied the caller owns its lifecycle (useful in tests
    for mock transports). Otherwise a short-lived client is created.
    """
    cleaned = (name or "").strip()
    if not cleaned:
        return RxNormResult(query=name or "", rxcui=None, ingredient=None, source="miss")

    cached = _read_cache(cleaned)
    if cached is not None:
        return cached

    owns_client = client is None
    if owns_client:
        client = httpx.Client(timeout=HTTP_TIMEOUT, headers=HEADERS)
    try:
        rxcui, canonical = _exact_lookup(client, cleaned)
        source = "exact"
        if not rxcui:
            rxcui, canonical = _approximate_lookup(client, cleaned)
            source = "approximate"

        if not rxcui:
            result = RxNormResult(
                query=cleaned, rxcui=None, ingredient=None, source="miss"
            )
            _write_cache(result)
            return result

        ingredient = _resolve_ingredient(client, rxcui) or canonical
        brand_names, synonyms = _extract_brands_and_synonyms(client, rxcui)
    finally:
        if owns_client:
            client.close()

    result = RxNormResult(
        query=cleaned,
        rxcui=str(rxcui),
        ingredient=ingredient,
        brand_names=brand_names,
        synonyms=synonyms,
        source=source,
    )
    _write_cache(result)
    return result
