"""India-specific endpoints: emergency numbers, banned-drug check, vaccination schedule, NHP + ICMR lookup."""
from __future__ import annotations

from fastapi import APIRouter, Query

from app.india import banned, icmr, nhp
from app.india.data_loader import (
    banned_drugs,
    emergency_numbers,
    icmr_guidelines,
    nhp_conditions,
    vaccination_schedule,
)

router = APIRouter(prefix="/api/india", tags=["india"])


@router.get("/emergency")
def emergency():
    """All curated Indian emergency numbers."""
    return emergency_numbers()


@router.get("/banned")
def banned_lookup(name: str = Query(..., min_length=2, max_length=80)):
    """Check whether a drug name matches a CDSCO banned ingredient/FDC or Schedule H1 entry."""
    return banned.check(name)


@router.get("/banned/list")
def banned_list():
    """Full curated CDSCO banned-drug + Schedule H1 list."""
    return banned_drugs()


@router.get("/vaccination")
def vaccination():
    """Universal Immunisation Programme (UIP) schedule."""
    return vaccination_schedule()


@router.get("/nhp")
def nhp_lookup(name: str = Query(..., min_length=2, max_length=80)):
    """Search curated NHP India condition summaries."""
    hits = nhp.search(name, k=3)
    return {
        "query": name,
        "count": len(hits),
        "results": [
            {
                "title": hit["chunk"]["title"],
                "url": hit["chunk"]["url"],
                "text": hit["chunk"]["text"],
                "aliases": hit["chunk"].get("also_called", []),
                "score": hit["score"],
            }
            for hit in hits
        ],
    }


@router.get("/nhp/list")
def nhp_list():
    """Full curated NHP India condition catalog."""
    return nhp_conditions()


@router.get("/icmr")
def icmr_lookup(name: str = Query(..., min_length=2, max_length=80)):
    """Search curated ICMR / NCDC guideline summaries."""
    hits = icmr.search(name, k=3)
    return {
        "query": name,
        "count": len(hits),
        "results": [
            {
                "title": hit["chunk"]["title"],
                "url": hit["chunk"]["url"],
                "text": hit["chunk"]["text"],
                "aliases": hit["chunk"].get("also_called", []),
                "score": hit["score"],
            }
            for hit in hits
        ],
    }


@router.get("/icmr/list")
def icmr_list():
    """Full curated ICMR guideline catalog."""
    return icmr_guidelines()
