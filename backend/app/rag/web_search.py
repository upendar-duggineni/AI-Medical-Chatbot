"""Trusted-domain web search fallback for the medical chatbot.

Used only when the local RAG pipelines (MedlinePlus, drug KBs, WHO fact
sheets, …) come back empty. The default provider is Tavily when
``TAVILY_API_KEY`` is set; otherwise the free DuckDuckGo search backend is
used. Every hit is restricted to a curated allow-list of medical sites so
the LLM never grounds its answer in an untrusted page.

The returned structure matches the shape used by ``search.py``:

    {
        "chunk": {"title": str, "url": str, "text": str, "source": str},
        "score": float,
        "coverage": 1.0,
        "retrieval_methods": ["web"],
    }
"""
from __future__ import annotations

import logging
import os
import re
from urllib.parse import urlparse

logger = logging.getLogger("rag.web_search")

DEFAULT_TRUSTED_DOMAINS: tuple[str, ...] = (
    # Global authorities
    "medlineplus.gov",
    "nlm.nih.gov",
    "cdc.gov",
    "nih.gov",
    "who.int",
    "mayoclinic.org",
    "nhs.uk",
    "healthdirect.gov.au",
    "fda.gov",
    "ema.europa.eu",
    "drugs.com",
    "merckmanuals.com",
    # India authorities
    "nhp.gov.in",
    "mohfw.gov.in",
    "icmr.gov.in",
    "cdsco.gov.in",
    "aiims.edu",
    "nimhans.ac.in",
    "pib.gov.in",
    # Well-moderated consumer medical references
    "medicalnewstoday.com",
    "healthline.com",
    "webmd.com",
)


def _trusted_domains() -> tuple[str, ...]:
    raw = os.getenv("WEB_SEARCH_TRUSTED_DOMAINS", "").strip()
    if not raw:
        return DEFAULT_TRUSTED_DOMAINS
    return tuple(d.strip().lower() for d in raw.split(",") if d.strip())


def _domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_trusted(url: str, allow: tuple[str, ...]) -> bool:
    host = _domain(url)
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in allow)


def _normalize_text(text: str) -> str:
    """Collapse whitespace and cap snippet length so the LLM prompt stays small."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:1200]


def _provider() -> str:
    """Pick 'tavily' | 'duckduckgo' | 'none' from env."""
    choice = os.getenv("WEB_SEARCH_PROVIDER", "auto").strip().lower()
    if choice == "tavily":
        return "tavily" if os.getenv("TAVILY_API_KEY") else "none"
    if choice == "duckduckgo":
        return "duckduckgo"
    # auto
    if os.getenv("TAVILY_API_KEY"):
        return "tavily"
    return "duckduckgo"


def _tavily_search(query: str, k: int, allow: tuple[str, ...]) -> list[dict]:
    """Search via Tavily's /search API. Uses ``include_domains`` natively."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    try:
        import httpx
    except ImportError:
        logger.warning("httpx is not installed; cannot reach Tavily")
        return []

    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": max(k, 5),
        "include_domains": list(allow),
        "include_answer": False,
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post("https://api.tavily.com/search", json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        logger.warning("Tavily search failed: %s", str(exc)[:200])
        return []

    results = data.get("results") or []
    return _shape_hits(results, k, allow, key_url="url", key_title="title",
                       key_text=("content", "raw_content"))


def _duckduckgo_search(query: str, k: int, allow: tuple[str, ...]) -> list[dict]:
    """Keyless DuckDuckGo search. Allow-list is enforced after the call."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        logger.info(
            "duckduckgo-search is not installed. "
            "Install it or set TAVILY_API_KEY to enable the web search fallback."
        )
        return []

    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max(k * 3, 15)))
    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s", str(exc)[:200])
        return []

    return _shape_hits(raw, k, allow, key_url=("href", "url"),
                       key_title="title", key_text=("body", "snippet"))


def _pick(item: dict, keys) -> str:
    if isinstance(keys, str):
        return str(item.get(keys) or "")
    for key in keys:
        value = item.get(key)
        if value:
            return str(value)
    return ""


def _shape_hits(
    raw_results: list,
    k: int,
    allow: tuple[str, ...],
    *,
    key_url,
    key_title,
    key_text,
) -> list[dict]:
    """Convert a provider's raw search results into our RAG hit shape."""
    hits: list[dict] = []
    for item in raw_results or []:
        if not isinstance(item, dict):
            continue
        url = _pick(item, key_url).strip()
        if not url or not _is_trusted(url, allow):
            continue
        title = _pick(item, key_title).strip() or "Web result"
        text = _normalize_text(_pick(item, key_text))
        if not text:
            continue
        score = item.get("score")
        try:
            score_val = float(score) if score is not None else 0.5
        except (TypeError, ValueError):
            score_val = 0.5
        hits.append(
            {
                "chunk": {
                    "title": title,
                    "url": url,
                    "text": text,
                    "source": "web-" + _domain(url),
                },
                "score": score_val,
                "coverage": 1.0,
                "retrieval_methods": ["web"],
            }
        )
        if len(hits) >= k:
            break
    return hits


def search(query: str, k: int = 5) -> list[dict]:
    """Return up to ``k`` trusted-domain web hits for ``query``.

    An empty list means the provider is not configured, returned nothing,
    or every result failed the trusted-domain filter. Callers treat an
    empty list the same as an empty RAG result.
    """
    query = re.sub(r"\s+", " ", (query or "")).strip()
    if not query or k <= 0:
        return []

    provider = _provider()
    allow = _trusted_domains()

    if provider == "tavily":
        return _tavily_search(query, k, allow)
    if provider == "duckduckgo":
        return _duckduckgo_search(query, k, allow)
    return []
