"""Medication information lookup via NLM RxNorm + MedlinePlus Connect.

Pathway:
  user types a drug name
    -> RxNorm (`/REST/rxcui.json?name=...`) resolves it to an RxCUI
    -> MedlinePlus Connect (`/service`) returns the official patient-education entry
    -> we parse it into a structured response

Explicitly educational. No dosing, no 'take this for X'. Safety layer runs first so
anything dose-shaped is refused before we touch the APIs.
"""
from __future__ import annotations

import html
import logging
import re

import httpx
from fastapi import APIRouter, HTTPException, Query

from app.rag import safety

logger = logging.getLogger("app.api.medication")
router = APIRouter(prefix="/api/medication", tags=["medication"])

RXNORM_URL = "https://rxnav.nlm.nih.gov/REST/rxcui.json"
RXNORM_APPROX = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
MEDLINEPLUS_CONNECT_URL = "https://connect.medlineplus.gov/service"
# RxNorm RxCUI code-system OID for the Connect service.
RXCUI_CODE_SYSTEM = "2.16.840.1.113883.6.88"
HTTP_TIMEOUT = 15.0
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}

DISCLAIMER = (
    "General education from MedlinePlus (U.S. National Library of Medicine). "
    "Not a prescription or dosing advice. Always check with a pharmacist or doctor "
    "before taking, changing or combining medicines."
)


def _strip_tags(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text or "", flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


async def _resolve_rxcui(client: httpx.AsyncClient, name: str) -> tuple[str | None, str | None]:
    """Return (rxcui, canonical_name). Falls back to approximateTerm if exact lookup fails."""
    r = await client.get(RXNORM_URL, params={"name": name})
    if r.is_success:
        data = r.json() or {}
        ids = (data.get("idGroup") or {}).get("rxnormId") or []
        if ids:
            return ids[0], (data.get("idGroup") or {}).get("name") or name

    # Approximate match for misspellings / brand names.
    r = await client.get(RXNORM_APPROX, params={"term": name, "maxEntries": 1})
    if r.is_success:
        candidates = ((r.json() or {}).get("approximateGroup") or {}).get("candidate") or []
        if candidates:
            cand = candidates[0]
            return cand.get("rxcui"), cand.get("name") or name

    return None, None


_SECTION_HEADINGS = {
    "uses": r"(?:why is this medication prescribed|what is this medication used for|uses?)",
    "precautions": r"(?:special precautions|precautions|what should i tell|important warning)",
    "side_effects": r"(?:side effects?|what side effects can this medication cause)",
}


def _split_sections(summary: str) -> dict[str, str]:
    """Best-effort heading splitter for MedlinePlus Connect drug summaries."""
    if not summary:
        return {}
    text = re.sub(r"\s+", " ", summary)

    # Find every heading match position; split between them.
    cuts: list[tuple[int, str, int]] = []
    for key, pat in _SECTION_HEADINGS.items():
        for m in re.finditer(pat + r"\s*[:?]?", text, flags=re.IGNORECASE):
            cuts.append((m.start(), key, m.end()))
    cuts.sort()
    if not cuts:
        return {}

    out: dict[str, str] = {}
    for i, (_start, key, end) in enumerate(cuts):
        stop = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
        chunk = text[end:stop].strip(" :.-")
        if chunk and key not in out:
            out[key] = chunk[:1200]
    return out


def _parse_connect(json_body: dict) -> list[dict]:
    feed = json_body.get("feed") or {}
    entries = feed.get("entry") or []
    out: list[dict] = []
    for entry in entries:
        title = ((entry.get("title") or {}).get("_value")) or ""
        summary = ((entry.get("summary") or {}).get("_value")) or ""
        link = entry.get("link") or []
        url = (link[0] or {}).get("href") if link else ""
        summary_text = _strip_tags(summary)
        sections = _split_sections(summary_text)
        if not title:
            continue
        out.append({
            "title": title.strip(),
            "url": url,
            "uses": sections.get("uses"),
            "precautions": sections.get("precautions"),
            "side_effects": sections.get("side_effects"),
            "summary_excerpt": (summary_text[:900] if not sections else None),
        })
    return out


@router.get("")
async def medication_info(
    name: str = Query(..., min_length=2, max_length=60),
):
    """Look up patient-education info for a medication by name."""
    cleaned = name.strip()

    verdict = safety.check(cleaned)
    if verdict["action"] == "dose":
        raise HTTPException(status_code=400, detail=verdict["message"])

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, headers=HEADERS) as client:
        try:
            rxcui, canonical = await _resolve_rxcui(client, cleaned)
        except Exception:
            logger.exception("RxNorm lookup failed")
            raise HTTPException(status_code=503, detail="Drug lookup service is unavailable right now.")

        if not rxcui:
            return {"query": cleaned, "results": [], "disclaimer": DISCLAIMER}

        try:
            r = await client.get(
                MEDLINEPLUS_CONNECT_URL,
                params={
                    "mainSearchCriteria.v.cs": RXCUI_CODE_SYSTEM,
                    "mainSearchCriteria.v.c": rxcui,
                    "informationRecipient.languageCode.c": "en",
                    "knowledgeResponseType": "application/json",
                },
            )
            r.raise_for_status()
            payload = r.json()
        except Exception:
            logger.exception("MedlinePlus Connect failed for rxcui=%s", rxcui)
            raise HTTPException(status_code=503, detail="Drug information service is unavailable right now.")

    results = _parse_connect(payload)
    return {
        "query": cleaned,
        "resolved": canonical or cleaned,
        "rxcui": rxcui,
        "results": results,
        "disclaimer": DISCLAIMER,
    }
