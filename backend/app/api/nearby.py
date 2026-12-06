"""Nearby medical facilities via OpenStreetMap Overpass API (free, no key)."""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import httpx
from fastapi import APIRouter, Query

logger = logging.getLogger("app.api.nearby")
router = APIRouter(prefix="/api/nearby", tags=["nearby"])

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
OVERPASS_TIMEOUT = 45.0
OVERPASS_RETRIES_PER_ENDPOINT = 2
OVERPASS_RETRY_BACKOFF_S = 0.8

# Progressive radius expansion: if we don't have `MIN_RESULTS` hits inside the
# requested radius, retry with a wider one. Caps at 25 km (Overpass limit for
# an around: query we're comfortable sending).
RADIUS_LADDER_M = [5_000, 10_000, 20_000, 25_000]
MIN_RESULTS_TARGET = 10


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _build_query(lat: float, lon: float, radius: int) -> str:
    # Hospitals, clinics, doctors, pharmacies and nursing homes; include nodes,
    # ways AND relations so multi-polygon hospital campuses are not missed.
    amenity_set = "hospital|clinic|doctors|pharmacy|nursing_home"
    healthcare_set = "hospital|clinic|doctor|pharmacy|nursing|centre"
    return f"""
    [out:json][timeout:25];
    (
      node["amenity"~"^({amenity_set})$"](around:{radius},{lat},{lon});
      way["amenity"~"^({amenity_set})$"](around:{radius},{lat},{lon});
      relation["amenity"~"^({amenity_set})$"](around:{radius},{lat},{lon});
      node["healthcare"~"^({healthcare_set})$"](around:{radius},{lat},{lon});
      way["healthcare"~"^({healthcare_set})$"](around:{radius},{lat},{lon});
      relation["healthcare"~"^({healthcare_set})$"](around:{radius},{lat},{lon});
    );
    out center tags;
    """.strip()


def _clean_url(raw: str | None) -> str | None:
    if not raw:
        return None
    url = raw.strip()
    if not url:
        return None
    # Some OSM entries store bare domains; add scheme so <a href> works.
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url.lstrip("/")
    return url


def _normalize_element(el: dict, lat: float, lon: float) -> dict[str, Any] | None:
    tags = el.get("tags") or {}
    name = tags.get("name") or tags.get("name:en") or tags.get("operator")
    if not name:
        return None

    if "lat" in el and "lon" in el:
        plat, plon = el["lat"], el["lon"]
    elif "center" in el:
        plat, plon = el["center"]["lat"], el["center"]["lon"]
    else:
        return None

    amenity = tags.get("amenity") or tags.get("healthcare") or "facility"
    address_parts = [
        tags.get("addr:housenumber"),
        tags.get("addr:street"),
        tags.get("addr:suburb") or tags.get("addr:city"),
        tags.get("addr:postcode"),
    ]
    address = ", ".join(p for p in address_parts if p) or None

    website = _clean_url(tags.get("website") or tags.get("contact:website") or tags.get("url"))
    phone = tags.get("phone") or tags.get("contact:phone") or tags.get("contact:mobile")
    operator = tags.get("operator") or tags.get("brand")

    return {
        "name": name,
        "kind": amenity,
        "operator": operator,
        "lat": plat,
        "lon": plon,
        "distance_m": round(_haversine_m(lat, lon, plat, plon)),
        "address": address,
        "phone": phone,
        "website": website,
        "emergency": tags.get("emergency") == "yes" or amenity == "hospital",
        "wheelchair": tags.get("wheelchair"),
        "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={plat},{plon}",
        # Primary link the frontend should open when the user taps the row.
        "primary_url": website or f"https://www.google.com/maps/search/?api=1&query={plat},{plon}",
    }


async def _overpass_fetch(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    radius: int,
    dead_endpoints: set[str] | None = None,
) -> dict | None:
    """Try each Overpass endpoint. Returns the first JSON payload, or None.

    Endpoints that fail this call are added to ``dead_endpoints`` so the outer
    radius-ladder loop doesn't hammer them again on the next attempt.
    """
    query = _build_query(lat, lon, radius)
    dead = dead_endpoints if dead_endpoints is not None else set()
    for endpoint in OVERPASS_ENDPOINTS:
        if endpoint in dead:
            continue
        last_exc: Exception | None = None
        for attempt in range(1, OVERPASS_RETRIES_PER_ENDPOINT + 1):
            try:
                resp = await client.post(endpoint, data={"data": query})
                # Retry transient upstream failures a short while before
                # giving up on this mirror entirely.
                if resp.status_code in (429, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"transient {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                if "json" not in resp.headers.get("content-type", ""):
                    raise ValueError("non-JSON content-type")
                return resp.json()
            except Exception as exc:
                last_exc = exc
                if attempt < OVERPASS_RETRIES_PER_ENDPOINT:
                    await asyncio.sleep(OVERPASS_RETRY_BACKOFF_S * attempt)
        logger.warning(
            "Overpass %s r=%d failed: %s", endpoint, radius, str(last_exc)[:160]
        )
        dead.add(endpoint)
    return None


@router.get("/hospitals")
async def nearby_hospitals(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius: int = Query(5000, ge=100, le=25000, description="Initial search radius in metres"),
    limit: int = Query(20, ge=1, le=50),
    min_results: int = Query(
        MIN_RESULTS_TARGET, ge=1, le=50,
        description="Expand radius until at least this many results are found.",
    ),
):
    """Return medical facilities near (lat, lon), sorted by distance.

    If fewer than ``min_results`` hits are found in the initial radius, the
    search is re-run with a progressively wider radius (5, 10, 20, 25 km)
    until the target is reached or the ladder is exhausted.
    """
    headers = {
        "User-Agent": "AI-Medical-Chatbot/1.0 (educational project)",
        "Accept": "application/json",
    }

    ladder = sorted({radius, *[r for r in RADIUS_LADDER_M if r >= radius]})
    hits: list[dict] = []
    used_radius = radius
    dead_endpoints: set[str] = set()

    async with httpx.AsyncClient(
        timeout=OVERPASS_TIMEOUT, headers=headers, follow_redirects=True
    ) as client:
        for r in ladder:
            # If every endpoint has failed for an earlier radius, don't keep
            # retrying — Overpass is probably down for this session.
            if len(dead_endpoints) >= len(OVERPASS_ENDPOINTS):
                break
            payload = await _overpass_fetch(client, lat, lon, r, dead_endpoints)
            if payload is None:
                continue
            elements = payload.get("elements") or []
            normalised = [n for n in (_normalize_element(e, lat, lon) for e in elements) if n]

            # Deduplicate: same hospital can be tagged as node + way + relation.
            seen: set[tuple[str, int, int]] = set()
            deduped: list[dict] = []
            for h in normalised:
                key = (h["name"].casefold(), round(h["lat"] * 1e4), round(h["lon"] * 1e4))
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(h)
            deduped.sort(key=lambda h: h["distance_m"])

            if len(deduped) >= min_results or r == ladder[-1]:
                hits = deduped
                used_radius = r
                break

    trimmed = hits[:limit]
    with_website = sum(1 for h in trimmed if h.get("website"))
    overpass_down = not hits and bool(dead_endpoints)

    return {
        "count": len(trimmed),
        "radius_m": used_radius,
        "query_lat": lat,
        "query_lon": lon,
        "with_website": with_website,
        "overpass_available": not overpass_down,
        # Always-present fallback: a Google Maps search for hospitals around
        # the user's location. The frontend can present this as the primary
        # CTA whenever Overpass is down.
        "google_maps_url": (
            f"https://www.google.com/maps/search/hospitals/@{lat},{lon},14z"
        ),
        "results": trimmed,
    }
