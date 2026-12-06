"""openFDA client: recalls and adverse events.

Free API, no key required. Rate limits:
- 240 requests/minute per IP
- 1000 requests/hour per IP

We keep each call cheap (single HTTP request, short timeout, bounded result count)
and surface a `rate_limited` flag back to callers instead of raising, so the chat
pipeline can degrade gracefully when the FDA throttles us.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import get_settings

logger = logging.getLogger("rag.drugs.openfda")

HTTP_TIMEOUT = 10.0
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}


@dataclass
class OpenFdaResult:
    source: str  # "recall" | "adverse_event"
    drug: str
    items: list[dict[str, Any]] = field(default_factory=list)
    rate_limited: bool = False
    error: str | None = None


def _url(path: str) -> str:
    base = get_settings().openfda_base_url.rstrip("/")
    return f"{base}/{path.lstrip('/')}"


def _is_rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    remaining = response.headers.get("x-ratelimit-remaining")
    if remaining is not None and remaining.strip() == "0":
        return True
    return False


def _normalize_recall(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "recall_number": entry.get("recall_number"),
        "status": entry.get("status"),
        "classification": entry.get("classification"),
        "reason": entry.get("reason_for_recall"),
        "product_description": entry.get("product_description"),
        "recall_initiation_date": entry.get("recall_initiation_date"),
        "state": entry.get("state"),
        "country": entry.get("country"),
    }


def _normalize_event(entry: dict[str, Any]) -> dict[str, Any]:
    reactions = [
        (r or {}).get("reactionmeddrapt")
        for r in (entry.get("patient") or {}).get("reaction") or []
    ]
    return {
        "report_id": entry.get("safetyreportid"),
        "received_date": entry.get("receivedate"),
        "serious": entry.get("serious") == "1",
        "reactions": [r for r in reactions if r][:10],
    }


def get_recalls(
    drug_name: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> OpenFdaResult:
    """Return the most recent recall entries that match `drug_name`."""
    name = (drug_name or "").strip()
    if not name:
        return OpenFdaResult(source="recall", drug=name)

    query = (
        f'openfda.generic_name:"{name}"'
        f'+OR+openfda.brand_name:"{name}"'
        f'+OR+product_description:"{name}"'
    )
    params = {"search": query, "limit": str(limit)}

    owns_client = client is None
    if owns_client:
        client = httpx.Client(timeout=HTTP_TIMEOUT, headers=HEADERS)
    try:
        resp = client.get(_url("enforcement.json"), params=params)
        if _is_rate_limited(resp):
            return OpenFdaResult(source="recall", drug=name, rate_limited=True)
        if resp.status_code == 404:
            # 404 from openFDA means "no matching results".
            return OpenFdaResult(source="recall", drug=name, items=[])
        if not resp.is_success:
            return OpenFdaResult(source="recall", drug=name, error=f"HTTP {resp.status_code}")
        results = (resp.json() or {}).get("results") or []
    except Exception as exc:
        logger.debug("openFDA recalls call failed for %s: %s", name, exc)
        return OpenFdaResult(source="recall", drug=name, error=str(exc)[:200])
    finally:
        if owns_client:
            client.close()

    return OpenFdaResult(
        source="recall",
        drug=name,
        items=[_normalize_recall(r) for r in results],
    )


def get_adverse_events(
    drug_name: str,
    *,
    limit: int = 5,
    client: httpx.Client | None = None,
) -> OpenFdaResult:
    """Return the most recent FAERS adverse-event reports that mention `drug_name`."""
    name = (drug_name or "").strip()
    if not name:
        return OpenFdaResult(source="adverse_event", drug=name)

    query = (
        f'patient.drug.openfda.generic_name:"{name}"'
        f'+OR+patient.drug.openfda.brand_name:"{name}"'
    )
    params = {"search": query, "limit": str(limit)}

    owns_client = client is None
    if owns_client:
        client = httpx.Client(timeout=HTTP_TIMEOUT, headers=HEADERS)
    try:
        resp = client.get(_url("event.json"), params=params)
        if _is_rate_limited(resp):
            return OpenFdaResult(source="adverse_event", drug=name, rate_limited=True)
        if resp.status_code == 404:
            return OpenFdaResult(source="adverse_event", drug=name, items=[])
        if not resp.is_success:
            return OpenFdaResult(source="adverse_event", drug=name, error=f"HTTP {resp.status_code}")
        results = (resp.json() or {}).get("results") or []
    except Exception as exc:
        logger.debug("openFDA events call failed for %s: %s", name, exc)
        return OpenFdaResult(source="adverse_event", drug=name, error=str(exc)[:200])
    finally:
        if owns_client:
            client.close()

    return OpenFdaResult(
        source="adverse_event",
        drug=name,
        items=[_normalize_event(r) for r in results],
    )
