"""Decide which knowledge namespaces a query should hit.

Returns a QueryRoute describing:
- kind: "drug" | "disease" | "mixed"
- drugs: list of RxNormResult for drug mentions found in the text
- namespaces: Pinecone namespaces to query

The default disease corpus lives in the empty/default namespace; drug content
lives in dedicated namespaces (medlineplus-drugs, dailymed-labels). A query
with ANY drug mention is at least "mixed" — we keep the disease namespace
too, because the user may be asking about a drug-condition combination
("ibuprofen for headache").
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import httpx

from app.core.config import get_settings

from . import rxnorm
from .rxnorm import RxNormResult

logger = logging.getLogger("rag.drugs.router")

# Hints that the user is clearly asking about a drug/medication even when the
# RxNorm lookup fails (misspellings, brand names, Indian-market trade names).
_DRUG_HINTS = re.compile(
    r"\b(medic(?:ine|ation)s?|pills?|tablets?|capsules?|dosage|dose|side[- ]?effects?|"
    r"interactions?|prescription|generic|brand|otc|antibiotics?|antivirals?|"
    r"paracetamol|acetaminophen|ibuprofen|aspirin|antihistamines?|statins?)\b",
    re.IGNORECASE,
)

# Hints that the user is asking about a disease/condition (even when no drug
# appears). Keeps the disease namespace in play for things like "dengue".
_DISEASE_HINTS = re.compile(
    r"\b(symptom|symptoms|disease|condition|infection|virus|outbreak|"
    r"diagnos\w*|syndrome|pain|fever|cough|cold|headache|rash|vomit|"
    r"diarrh\w*|allerg\w*|pregnan\w*|cancer)\b",
    re.IGNORECASE,
)

# Candidate drug tokens we try RxNorm on. 3+ letter words, no numbers, no stopwords.
_STOP_TOKENS = {
    "the", "and", "for", "with", "have", "from", "what", "when", "where", "which",
    "about", "that", "this", "are", "you", "me", "my", "i", "a", "an", "of", "to",
    "is", "it", "or", "on", "in", "at", "by", "can", "do", "does", "should", "has",
    "had", "been", "will", "would", "could", "may", "might", "please", "tell",
    "take", "taking", "taken", "safe", "home", "today", "year", "day", "week",
    "month", "hour", "night", "any",
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


@dataclass
class QueryRoute:
    kind: str                           # "drug" | "disease" | "mixed"
    drugs: list[RxNormResult] = field(default_factory=list)
    namespaces: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "drugs": [d.to_dict() for d in self.drugs],
            "namespaces": self.namespaces,
            "reason": self.reason,
        }


def _candidate_tokens(text: str, max_candidates: int = 8) -> list[str]:
    """Pull plausible drug-name tokens out of the query."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _WORD_RE.finditer(text or ""):
        tok = m.group(0)
        low = tok.lower()
        if low in _STOP_TOKENS or low in seen:
            continue
        seen.add(low)
        out.append(tok)
        if len(out) >= max_candidates:
            break
    return out


_INDIA_HINTS = re.compile(
    r"\b(india|indian|bharat|delhi|mumbai|bangalore|bengaluru|hyderabad|chennai|kolkata|pune|"
    r"ayushman|cdsco|aiims|icmr|mohfw|dengue|chikungunya|kala[- ]?azar|filariasis|japanese "
    r"encephalitis|typhoid|enteric fever|rupees|rupee|inr|\brs\.?\b|uip|tele[- ]?manas|"
    r"112|108|102|14416|1098|1800[- ]?\d)",
    re.IGNORECASE,
)


def is_india_context(text: str) -> bool:
    return bool(_INDIA_HINTS.search(text or ""))


def _disease_namespace() -> str:
    return get_settings().pinecone_namespace or ""


def _drug_namespaces(india: bool = False) -> list[str]:
    """Drug namespaces, with WHO fact sheets appended for India-context queries."""
    s = get_settings()
    out = [s.pinecone_namespace_medlineplus_drugs, s.pinecone_namespace_dailymed_labels]
    if india:
        out.append(s.pinecone_namespace_who_factsheets)
    return out


def _who_namespace() -> str:
    return get_settings().pinecone_namespace_who_factsheets


def route_query(
    query: str,
    *,
    client: httpx.Client | None = None,
) -> QueryRoute:
    """Classify a user query and return the namespaces to retrieve from."""
    text = (query or "").strip()
    if not text:
        return QueryRoute(kind="disease", namespaces=[_disease_namespace()], reason="empty")

    settings = get_settings()
    if not settings.enable_drug_rag:
        return QueryRoute(
            kind="disease",
            namespaces=[_disease_namespace()],
            reason="drug routing disabled",
        )

    resolved: list[RxNormResult] = []
    for token in _candidate_tokens(text):
        try:
            result = rxnorm.normalize(token, client=client)
        except Exception as exc:  # defensive; RxNorm must not break retrieval
            logger.debug("RxNorm normalize(%r) failed: %s", token, exc)
            continue
        if result.rxcui:
            resolved.append(result)

    has_drug_hint = bool(_DRUG_HINTS.search(text))
    has_disease_hint = bool(_DISEASE_HINTS.search(text))
    india = is_india_context(text)

    if resolved and has_disease_hint:
        return QueryRoute(
            kind="mixed",
            drugs=resolved,
            namespaces=_drug_namespaces(india) + [_disease_namespace()],
            reason=f"rxnorm match with disease vocabulary{' + india context' if india else ''}",
        )

    if resolved:
        if has_drug_hint:
            return QueryRoute(
                kind="drug",
                drugs=resolved,
                namespaces=_drug_namespaces(india),
                reason=f"rxnorm match with drug vocabulary{' + india context' if india else ''}",
            )
        # Resolved drug but no vocabulary either way — treat as mixed to be safe.
        return QueryRoute(
            kind="mixed",
            drugs=resolved,
            namespaces=_drug_namespaces(india) + [_disease_namespace()],
            reason="rxnorm match, vocabulary ambiguous",
        )

    if has_drug_hint and not has_disease_hint:
        return QueryRoute(
            kind="drug",
            namespaces=_drug_namespaces(india),
            reason="drug vocabulary without a resolvable drug name",
        )

    if has_drug_hint and has_disease_hint:
        return QueryRoute(
            kind="mixed",
            namespaces=_drug_namespaces(india) + [_disease_namespace()],
            reason="drug + disease vocabulary",
        )

    # Pure disease question. India context → also include WHO fact sheets.
    if india:
        return QueryRoute(
            kind="disease",
            namespaces=[_who_namespace(), _disease_namespace()],
            reason="india context, no drug signal",
        )

    return QueryRoute(
        kind="disease",
        namespaces=[_disease_namespace()],
        reason="no drug signal detected",
    )
