"""Drug knowledge API: RxNorm lookup + Orange Book equivalents + openFDA recalls."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from app.rag import safety
from app.rag.drugs import openfda, orange_book, rxnorm

logger = logging.getLogger("app.api.drugs")
router = APIRouter(prefix="/api/drugs", tags=["drugs"])


@router.get("/lookup")
def lookup(name: str = Query(..., min_length=2, max_length=60)):
    """Return the RxNorm normalization of a drug name."""
    cleaned = name.strip()

    # Dose-shaped queries never travel through drug lookup.
    verdict = safety.check(cleaned)
    if verdict["action"] == "dose":
        raise HTTPException(status_code=400, detail=verdict["message"])

    try:
        result = rxnorm.normalize(cleaned)
    except Exception:
        logger.exception("RxNorm normalize failed for %r", cleaned)
        raise HTTPException(status_code=503, detail="Drug lookup service is unavailable right now.")
    return result.to_dict()


@router.get("/equivalents")
def equivalents(
    ingredient: str = Query(..., min_length=2, max_length=80),
    strength: str | None = Query(None, max_length=40),
):
    """Return FDA Orange Book therapeutic equivalents for an ingredient."""
    rows = orange_book.find_equivalents(ingredient, strength=strength)
    return {
        "ingredient": ingredient,
        "strength": strength,
        "count": len(rows),
        "results": rows,
    }


@router.get("/recalls")
def recalls(name: str = Query(..., min_length=2, max_length=60), limit: int = Query(5, ge=1, le=20)):
    """Return the most recent openFDA recall entries that match the drug name."""
    res = openfda.get_recalls(name, limit=limit)
    if res.error:
        raise HTTPException(status_code=502, detail=f"openFDA error: {res.error}")
    return {
        "drug": res.drug,
        "rate_limited": res.rate_limited,
        "count": len(res.items),
        "results": res.items,
    }


@router.get("/adverse-events")
def adverse_events(name: str = Query(..., min_length=2, max_length=60), limit: int = Query(5, ge=1, le=20)):
    """Return recent FAERS adverse-event reports that mention the drug."""
    res = openfda.get_adverse_events(name, limit=limit)
    if res.error:
        raise HTTPException(status_code=502, detail=f"openFDA error: {res.error}")
    return {
        "drug": res.drug,
        "rate_limited": res.rate_limited,
        "count": len(res.items),
        "results": res.items,
    }
