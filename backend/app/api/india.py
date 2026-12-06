"""India-specific endpoints: emergency numbers, banned-drug check, vaccination schedule."""
from __future__ import annotations

from fastapi import APIRouter, Query

from app.india import banned
from app.india.data_loader import (
    banned_drugs,
    emergency_numbers,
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
