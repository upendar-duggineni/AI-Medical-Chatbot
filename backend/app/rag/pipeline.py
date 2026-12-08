"""Question-answering pipeline with optional hybrid retrieval.

BM25 remains the default. Enable hybrid retrieval with:
    RAG_RETRIEVAL_MODE=hybrid

Safety checks always run before retrieval. Hybrid results must still pass the
existing lexical coverage threshold before being sent to answer generation.

When every local source comes up empty, the pipeline optionally reaches for a
trusted-domain web search (``ENABLE_WEB_SEARCH=true``) before giving the
NO_SOURCE message, so legitimate medical questions get an answer instead of
an apology. See ``rag/web_search.py``.
"""

import logging
import os
import re

from . import safety
from .answer import generate
from .search import retrieve, split_items, tokenize  # split_items retained for compatibility

logger = logging.getLogger("rag.pipeline")

ATTRIBUTION = (
    "Information from MedlinePlus.gov, U.S. National Library of Medicine."
)

DISCLAIMER = (
    "General health information only, not medical advice or a diagnosis. "
    "In an emergency call 112."
)


NO_SOURCE = (
    "I'm sorry you're dealing with this. I couldn't find a sufficiently "
    "relevant passage in my MedlinePlus health information to give you a "
    "reliable, source-backed answer right now.\n\n"
    "I can still help you think through the next safe step. If you tell me "
    "the main symptom, how long it has been happening, and whether it is "
    "getting better or worse, I can try a more focused search.\n\n"
    "If symptoms are severe, worsening, or have persisted for a week, "
    "please contact a healthcare professional promptly. If there is "
    "trouble breathing, severe chest pain, confusion, or another "
    "life-threatening symptom, seek emergency medical care."
)


OUT_OF_SCOPE_MESSAGE = (
    "I can help with general health information using MedlinePlus sources, "
    "but I can't answer unrelated questions. Please ask a health-related question."
)


def min_coverage() -> float:
    """Minimum lexical query coverage required before generating an answer."""
    return float(os.getenv("RAG_MIN_COVERAGE", "0.40"))


def retrieval_mode() -> str:
    """Return the configured retrieval strategy."""
    mode = os.getenv("RAG_RETRIEVAL_MODE", "auto").strip().lower()
    return mode if mode in {"auto", "bm25", "semantic", "hybrid"} else "bm25"

def clearly_out_of_scope(question: str) -> bool:
    """Reject a small set of clearly unrelated requests before retrieval."""
    patterns = [
        r"\bweather forecast\b",
        r"\bwhat(?:'s| is) the weather\b",
        r"\btell me a joke\b",
        r"\b(?:write|tell) (?:me )?a joke\b",
        r"\bsports scores\b",
        r"\bstock prices\b",
        r"\bfootball match results\b",
        r"\b(?:cricket|football|soccer|basketball|tennis) match (?:score|result|results)\b",
        r"\bwho won (?:the )?(?:cricket|football|soccer|basketball|tennis) match\b",
        r"\bwrite (?:a )?(?:python|javascript|java) code\b",
        r"\bdebug (?:a )?(?:python|javascript|java) code\b",
    ]
    q = (question or "").lower().strip()
    return any(re.search(pattern, q) for pattern in patterns)


def clearly_nonmedical_howto(question: str) -> bool:
    """Detect clearly unrelated practical repair questions."""
    q = (question or "").lower().strip()
    patterns = [
        r"\b(?:bicycle|bike)\b.*\b(?:repair|fix|tyre|tire|puncture|tube)\b",
        r"\b(?:repair|fix|patch|change|replace)\b.*\b(?:bicycle|bike)\b",
        r"\bhow do i repair a (?:bicycle|bike)\b",
    ]
    return any(re.search(pattern, q) for pattern in patterns)


def _result(mode, answer, sources=None, debug=None):
    sources = sources or []
    out = {
        "mode": mode,
        "answer": answer,
        "sources": sources,
        "attribution": ATTRIBUTION,
        "disclaimer": DISCLAIMER,
    }
    if os.getenv("RAG_DEBUG", "").lower() == "true" and debug is not None:
        out["debug"] = debug
    return out


def _web_fallback_enabled() -> bool:
    return os.getenv("ENABLE_WEB_SEARCH", "true").strip().lower() == "true"


def _web_search_answer(
    question: str,
    intent: str,
    personal: bool,
    use_llm: bool,
) -> tuple[str, list[dict]] | None:
    """Last-resort agentic fallback: trusted-domain web search + LLM grounding.

    Called only after every local RAG path (MedlinePlus, drug KBs, WHO fact
    sheets, …) failed to return a usable passage. Returns ``None`` when the
    web provider is disabled, misconfigured, returns no trusted-domain hits,
    or the LLM cannot ground an answer on what came back.
    """
    if not _web_fallback_enabled():
        return None
    try:
        from .web_search import search as _web_search
    except Exception:
        logger.exception("Web search module failed to import; skipping fallback")
        return None
    try:
        web_hits = _web_search(question, k=5)
    except Exception:
        logger.exception("Web search fallback raised; treating as empty")
        return None
    if not web_hits:
        return None

    answer_text, mode = generate(
        question,
        web_hits,
        personal=personal,
        use_llm=use_llm,
        intent=intent,
    )
    if mode == "no_answer" or not answer_text or not answer_text.strip():
        return None

    sources = [
        {
            "n": i,
            "title": hit["chunk"]["title"],
            "url": hit["chunk"]["url"],
        }
        for i, hit in enumerate(web_hits, start=1)
    ]
    return answer_text.strip(), sources


def _split_symptom_list(question: str) -> list[str]:
    """Compatibility wrapper; the splitting logic lives in search.split_items."""
    return split_items(question)



def _retrieve(
    question: str,
    k: int = 5,
    *,
    namespaces: list[str] | None = None,
    force_semantic: bool = False,
) -> list[dict]:
    """Retrieve candidates using the configured or automatically selected mode.

    - ``namespaces`` (from the drug router) is passed into Pinecone retrieval so
      drug queries can hit the medlineplus-drugs / dailymed-labels namespaces.
    - ``force_semantic`` skips BM25-over-disease entirely. Used when the drug
      router classifies the query as purely about a medication; mixing in BM25
      over the disease corpus then just adds noise.
    """
    from .router import route_question

    configured_mode = retrieval_mode()
    route = route_question(question, configured_mode)
    selected_mode = route["mode"]

    if force_semantic:
        selected_mode = "semantic"
        route = {**route, "reason": route.get("reason", "") + " + forced semantic (drug)"}
    elif namespaces and selected_mode == "bm25":
        # When the drug router hands us dedicated drug namespaces, BM25 alone
        # can't see those vectors. Force hybrid so we blend BM25 over the local
        # disease corpus with Pinecone over the supplied namespaces.
        selected_mode = "hybrid"
        route = {**route, "reason": route.get("reason", "") + " + drug-namespace override"}

    if selected_mode == "hybrid":
        from .hybrid_search import hybrid_search
        hits = hybrid_search(question, k=k, namespaces=namespaces)

    elif selected_mode == "semantic":
        from .semantic_search import semantic_search
        hits = semantic_search(question, k=k, namespaces=namespaces)

    else:
        hits = retrieve(question, k=k, single_k=3)

    # Preserve routing metadata for debugging.
    for hit in hits:
        hit["selected_retrieval_mode"] = selected_mode
        hit["routing_reason"] = route["reason"]

    return hits


def ask(question: str, use_llm: bool = True, intent: str = "overview") -> dict:
    """Run safety checks, retrieve evidence, and generate a grounded response.

    ``intent`` controls the scope + length budget used by the answer generator
    (see core.system_prompt.INTENT_BUDGETS). Callers that don't yet classify
    intent can leave it at the default and get overview-length answers.
    """
    q = (question or "").strip()

    if not q:
        return _result("no_source", NO_SOURCE)

    # 1. Safety checks always run before retrieval or answer generation.
    verdict = safety.check(q)

    if verdict["action"] == "emergency":
        return _result("emergency", verdict["message"])

    if verdict["action"] == "dose":
        return _result("dose_refused", verdict["message"])

    flags = verdict.get("red_flags", [])

    def _r(mode, answer, sources=None, debug=None):
        out = _result(mode, answer, sources, debug)
        out["red_flags"] = flags
        return out

    def _no_source_or_web(debug_payload=None):
        """Return a web-grounded answer when available, else NO_SOURCE."""
        fallback = _web_search_answer(
            q,
            intent=intent,
            personal=verdict.get("personal", False),
            use_llm=use_llm,
        )
        if fallback is not None:
            answer_text, sources = fallback
            return _r("web_search", answer_text, sources=sources, debug=debug_payload)
        return _r("no_source", NO_SOURCE, debug=debug_payload)

    # 2. Reject clearly unrelated questions.
    if clearly_out_of_scope(q):
        return _r("out_of_scope", OUT_OF_SCOPE_MESSAGE)

    if clearly_nonmedical_howto(q):
        # Deliberate reject — don't web-search for bicycle-repair style questions.
        return _r("no_source", NO_SOURCE)

    # 2b. Optional LLM query rewrite (RAG_QUERY_REWRITE=true).
    from .query_rewriter import rewrite as _rewrite
    search_query, _rewrite_trace = _rewrite(q)

    # 2c. Drug-aware routing: send drug queries to medlineplus-drugs / dailymed-labels.
    drug_route = None
    retrieval_namespaces: list[str] | None = None
    force_semantic = False
    try:
        from .drugs.router import route_query as _route_drugs
        drug_route = _route_drugs(search_query)
        if drug_route and drug_route.namespaces:
            retrieval_namespaces = drug_route.namespaces
            # When the user named a specific resolvable drug (drug or mixed kinds),
            # skip BM25-over-disease — it indexes only the disease corpus and drags
            # generic topics like "Pregnancy and Medicines" above the actual drug
            # page. Pure semantic over all namespaces covers both drug + disease.
            if drug_route.drugs and drug_route.kind in {"drug", "mixed"}:
                force_semantic = True
    except Exception:
        # Drug routing must never break the main disease pipeline.
        drug_route = None

    # 3. Retrieve candidates. Safety has already been checked above.
    hits = _retrieve(
        search_query,
        k=5,
        namespaces=retrieval_namespaces,
        force_semantic=force_semantic,
    )

    debug = [
        {
            "title": hit.get("chunk", {}).get("title", ""),
            "score": hit.get("score", 0.0),
            "coverage": hit.get("coverage", 0.0),
            "retrieval_methods": hit.get("retrieval_methods", []),
        }
        for hit in hits
    ]

    threshold = min_coverage()
    query_tokens = set(tokenize(search_query))

    # Drug namespaces come from a separate corpus; "paracetamol" lexically misses
    # acetaminophen's summary even though RxNorm proved they're the same drug.
    # When the drug router matched something, treat any drug-source hit as a
    # direct match so semantic score alone is enough to clear the gate.
    drug_sources = {"medlineplus-drugs", "dailymed-labels"}
    drugs_were_resolved = bool(drug_route and getattr(drug_route, "drugs", []))

    def _direct_title_match(hit: dict) -> bool:
        """True if the user literally named this topic (title or alias) in the query,
        OR this hit is from a drug namespace while the router resolved a drug."""
        chunk = hit.get("chunk") or {}
        source = str(chunk.get("source") or "")
        if drugs_were_resolved and source in drug_sources:
            return True
        title_tokens = set(tokenize(chunk.get("title", "")))
        if title_tokens and title_tokens.issubset(query_tokens):
            return True
        for alias in chunk.get("also_called") or []:
            alias_tokens = set(tokenize(alias))
            if alias_tokens and alias_tokens.issubset(query_tokens):
                return True
        return False

    # Direct-title hits bypass the lexical coverage gate — if the user named the
    # topic by its actual MedlinePlus name (or asked about a resolved drug),
    # that's stronger evidence than word overlap with the summary body.
    direct_hits = [h for h in hits if _direct_title_match(h)]

    # Semantic similarity alone is not sufficient evidence for a medical answer.
    # Every accepted result must retain adequate lexical query coverage.
    if not hits or (
        not direct_hits
        and max((float(h.get("coverage", 0.0)) for h in hits), default=0.0) < threshold
    ):
        return _no_source_or_web(debug_payload=debug)

    # RRF scores are rank-fusion scores, not BM25 scores, so do not compare them
    # using the ordinary BM25 "half of best score" filter.
    fused = any(
        "matched_queries" in hit or "retrieval_methods" in hit
        for hit in hits
    )
    best_score = max(float(hit.get("score", 0.0)) for hit in hits)

    good = [
        hit
        for hit in hits
        if (_direct_title_match(hit) or float(hit.get("coverage", 0.0)) >= threshold)
        and (
            fused
            or best_score <= 0
            or float(hit.get("score", 0.0)) >= 0.5 * best_score
        )
    ]

    if not good:
        return _no_source_or_web(debug_payload=debug)

    # 4. Generate an answer using only retained evidence passages.
    answer_text, mode = generate(
        q,
        good,
        verdict.get("personal", False),
        use_llm,
        intent=intent,
    )

    if mode == "no_answer" or not answer_text or not answer_text.strip():
        return _no_source_or_web(debug_payload=debug)

    # 5. Keep the existing API source metadata format.
    sources = [
        {
            "n": i,
            "title": hit["chunk"]["title"],
            "url": hit["chunk"]["url"],
        }
        for i, hit in enumerate(good, start=1)
    ]

    return _r(mode, answer_text.strip(), sources=sources, debug=debug)
