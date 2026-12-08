"""Phase 11: LangGraph orchestration.

One compiled graph drives every info-mode turn. Each node is a small,
testable function that wraps pieces that already existed in pipeline.py /
tools.py / web_search.py:

    START
      ↓
    safety ─────(emergency|dose)────────────► END
      ↓ allow
    scope ──────(out_of_scope|howto)────────► END
      ↓ in_scope
    classify  (intent + topic)
      ↓
    tool_selector  (pick primary: drugs | who | medlineplus)
      ↓
    retrieve
      ↓
    filter_hits
      ├── hits  ──► ground ──► END
      └── empty ──► web_fallback ──► END

Three guarantees the graph gives on top of the legacy loop:

  1. SELECT THE APPROPRIATE EXTERNAL TOOL
       tool_selector reads the drug router + India context and primes the
       retrieve step; web_fallback is reached only when every local source
       missed. The ``tools_tried`` list is attached to the result.

  2. RELIABLE REFERENCES
       Every non-error reply carries a ``reference_source`` label alongside
       the citation list. Nothing is answered without a source.

  3. CONVERSATION CONTEXT
       The rolling transcript (``session.recent_turns``) is injected into
       the grounding prompt so follow-ups like "and causes?" resolve
       against the prior topic.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional, TypedDict

from . import safety as safety_mod
from .answer import generate
from .intent import classify_intent
from .pipeline import (
    ATTRIBUTION,
    DISCLAIMER,
    NO_SOURCE,
    OUT_OF_SCOPE_MESSAGE,
    _retrieve,
    _web_search_answer,
    clearly_nonmedical_howto,
    clearly_out_of_scope,
    min_coverage,
)
from .search import tokenize
from .state import get_session

logger = logging.getLogger("rag.graph")

_VALID_INTENTS = {
    "overview",
    "symptoms",
    "causes",
    "treatment",
    "prevention",
    "when_to_worry",
    "self_care",
    "summary",
}


class GraphState(TypedDict, total=False):
    session_id: str
    question: str
    use_llm: bool
    history: list[dict]
    intent: str
    topic: Optional[str]
    primary_tool: str
    india_context: bool
    tools_tried: list[str]
    reference_source: Optional[str]
    red_flags: list[str]
    personal: bool
    hits: list[dict]
    answer: str
    sources: list[dict]
    mode: str
    next_step: Optional[str]
    risk: Optional[str]
    trace: list[str]
    done: bool


# ------------------------------------------------------------------ helpers

def _trace(state: GraphState, note: str) -> None:
    state.setdefault("trace", []).append(note)


def _append_tool(state: GraphState, name: str) -> None:
    tried = list(state.get("tools_tried") or [])
    if name not in tried:
        tried.append(name)
    state["tools_tried"] = tried


# ------------------------------------------------------------------ nodes

def node_safety(state: GraphState) -> GraphState:
    verdict = safety_mod.check(state["question"])
    state["red_flags"] = verdict.get("red_flags", [])
    state["personal"] = verdict.get("personal", False)
    _trace(state, f"safety -> {verdict['action']}")

    if verdict["action"] == "emergency":
        state["mode"] = "emergency"
        state["answer"] = verdict["message"]
        state["next_step"] = verdict["message"]
        state["risk"] = "emergency"
        state["reference_source"] = "Emergency protocol (rules)"
        state["done"] = True
    elif verdict["action"] == "dose":
        state["mode"] = "dose_refused"
        state["answer"] = verdict["message"]
        state["reference_source"] = "Safety policy (rules)"
        state["done"] = True
    return state


def node_scope(state: GraphState) -> GraphState:
    q = state["question"]
    if clearly_out_of_scope(q):
        state["mode"] = "out_of_scope"
        state["answer"] = OUT_OF_SCOPE_MESSAGE
        state["reference_source"] = None
        state["done"] = True
        _trace(state, "scope -> out_of_scope")
    elif clearly_nonmedical_howto(q):
        state["mode"] = "no_source"
        state["answer"] = NO_SOURCE
        state["reference_source"] = None
        state["done"] = True
        _trace(state, "scope -> non-medical howto")
    return state


def node_classify(state: GraphState) -> GraphState:
    classification = classify_intent(
        state["question"],
        use_llm=state.get("use_llm", True),
    )
    intent = classification.get("intent", "overview")
    state["intent"] = intent if intent in _VALID_INTENTS else "overview"
    state["topic"] = classification.get("topic")
    _trace(
        state,
        f"classify -> intent={state['intent']} topic={state['topic']!r}",
    )
    return state


def node_tool_selector(state: GraphState) -> GraphState:
    """Pick the primary retrieval tool based on query signals.

    drug_router.kind == drug           → MedlinePlus Drugs + DailyMed
    India context + disease-like query → NHP India + ICMR (+ WHO + MedlinePlus)
    otherwise                          → MedlinePlus
    """
    q = state["question"]
    primary = "medlineplus"
    ref = "MedlinePlus (U.S. NLM)"
    india_ctx = False
    try:
        from .drugs.router import is_india_context, route_query
        drug_route = route_query(q)
        india_ctx = is_india_context(q)
        if drug_route and drug_route.drugs and drug_route.kind in {"drug", "mixed"}:
            primary = "drugs"
            ref = "MedlinePlus Drugs + DailyMed (FDA)"
        elif india_ctx:
            primary = "nhp-india"
            ref = "NHP India + ICMR + WHO fact sheets"
    except Exception:
        logger.exception("tool_selector: drug router failed; defaulting to medlineplus")

    state["primary_tool"] = primary
    state["india_context"] = india_ctx
    state["reference_source"] = ref
    state["tools_tried"] = []
    _trace(state, f"tool_selector -> {primary} (india_ctx={india_ctx})")
    return state


def _merge_hits(primary: list[dict], extras: list[dict], cap: int) -> list[dict]:
    """Interleave extras in front of primary hits, de-duplicating by URL.

    India-source hits (NHP, ICMR) always lead when India context fires so
    the LLM grounds on the India-specific guidance first.
    """
    seen: set[str] = set()
    merged: list[dict] = []
    for hit in extras + primary:
        chunk = hit.get("chunk") or {}
        url = str(chunk.get("url") or "").strip()
        key = url or chunk.get("title", "")
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
        if len(merged) >= cap:
            break
    return merged


def node_retrieve(state: GraphState) -> GraphState:
    """Pull evidence from the local KBs.

    - Primary RAG via ``pipeline._retrieve`` (BM25 / semantic / hybrid, with
      drug-router namespaces when applicable).
    - When India context fires, additionally search NHP India and ICMR and
      merge their hits in front so the LLM sees India-specific guidance
      first.

    ``tools_tried`` lists only tools that actually contributed hits.
    ``primary_tool`` is a hint from the selector, not a promise of what ran.
    """
    q = state["question"]
    hits = _retrieve(q, k=5)
    base_label = "drugs" if state.get("primary_tool") == "drugs" else "medlineplus"
    if hits:
        _append_tool(state, base_label)
    _trace(state, f"retrieve.{base_label} -> {len(hits)} hits")

    if state.get("india_context"):
        india_hits: list[dict] = []
        try:
            from ..india.nhp import search as nhp_search
            nhp_hits = nhp_search(q, k=3)
            if nhp_hits:
                india_hits.extend(nhp_hits)
                _append_tool(state, "nhp-india")
                _trace(state, f"retrieve.nhp -> {len(nhp_hits)} hits")
        except Exception:
            logger.exception("retrieve.nhp failed; continuing")

        try:
            from ..india.icmr import search as icmr_search
            icmr_hits = icmr_search(q, k=2)
            if icmr_hits:
                india_hits.extend(icmr_hits)
                _append_tool(state, "icmr")
                _trace(state, f"retrieve.icmr -> {len(icmr_hits)} hits")
        except Exception:
            logger.exception("retrieve.icmr failed; continuing")

        if india_hits:
            hits = _merge_hits(hits, india_hits, cap=6)
            # Tighten the reference label to what actually produced hits.
            labels = []
            if any(h.get("chunk", {}).get("source") == "nhp-india" for h in hits):
                labels.append("NHP India (MoHFW)")
            if any(h.get("chunk", {}).get("source") == "icmr" for h in hits):
                labels.append("ICMR")
            if any(
                h.get("chunk", {}).get("source") not in {"nhp-india", "icmr"}
                for h in hits
            ):
                labels.append("WHO + MedlinePlus")
            if labels:
                state["reference_source"] = " + ".join(labels)

    state["hits"] = hits
    _trace(state, f"retrieve.merged -> {len(hits)} hits")
    return state


def node_filter_hits(state: GraphState) -> GraphState:
    """Apply the same coverage + direct-title gate the legacy pipeline uses.

    India-source hits (NHP, ICMR) carry curated coverage=1.0 and bypass the
    threshold; they are authoritative lookups by design.
    """
    threshold = min_coverage()
    hits = state.get("hits") or []
    query_tokens = set(tokenize(state["question"]))
    india_sources = {"nhp-india", "icmr"}

    def is_direct(hit: dict) -> bool:
        chunk = hit.get("chunk") or {}
        if str(chunk.get("source") or "") in india_sources:
            return True
        title_tokens = set(tokenize(chunk.get("title", "")))
        if title_tokens and title_tokens.issubset(query_tokens):
            return True
        for alias in chunk.get("also_called") or []:
            alias_tokens = set(tokenize(alias))
            if alias_tokens and alias_tokens.issubset(query_tokens):
                return True
        return False

    direct = [h for h in hits if is_direct(h)]
    if not direct:
        best_cov = max((float(h.get("coverage", 0.0)) for h in hits), default=0.0)
        if best_cov < threshold:
            state["hits"] = []
            _trace(state, f"filter -> dropped all (best_coverage={best_cov:.2f})")
            return state

    good = [
        h for h in hits
        if is_direct(h) or float(h.get("coverage", 0.0)) >= threshold
    ]
    state["hits"] = good
    _trace(state, f"filter -> {len(good)} passing")
    return state


def node_web_fallback(state: GraphState) -> GraphState:
    """Last-resort trusted-domain web search. Always terminates."""
    out = _web_search_answer(
        state["question"],
        intent=state.get("intent", "overview"),
        personal=state.get("personal", False),
        use_llm=state.get("use_llm", True),
    )
    if out is not None:
        answer, sources = out
        state["answer"] = answer
        state["sources"] = sources
        state["mode"] = "web_search"
        state["reference_source"] = "Trusted web (allow-listed medical sites)"
        _append_tool(state, "web")
        _trace(state, "web_fallback -> grounded")
    else:
        state["answer"] = NO_SOURCE
        state["sources"] = []
        state["mode"] = "no_source"
        state["reference_source"] = None
        _trace(state, "web_fallback -> empty")
    state["done"] = True
    return state


def _history_block(history: list[dict]) -> str:
    """Render the rolling transcript into a short prompt-safe block."""
    if not history:
        return ""
    lines: list[str] = []
    for turn in history[-6:]:
        role = turn.get("role", "user")
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        label = "USER" if role == "user" else "ASSISTANT"
        lines.append(f"{label}: {content[:400]}")
    if not lines:
        return ""
    return (
        "Recent conversation (for context; do not repeat verbatim):\n"
        + "\n".join(lines)
        + "\n\nCurrent user question:\n"
    )


def node_ground(state: GraphState) -> GraphState:
    """Gemini-ground the answer. Passes short history for follow-up questions."""
    hits = state.get("hits") or []
    if not hits:
        # Defensive: the edge from filter_hits should never route an empty
        # hit list here, but keep the graph safe either way.
        state["answer"] = NO_SOURCE
        state["mode"] = "no_source"
        state["sources"] = []
        state["reference_source"] = None
        state["done"] = True
        return state

    history = state.get("history") or []
    prefix = _history_block(history)
    augmented = (prefix + state["question"]) if prefix else state["question"]

    answer_text, mode = generate(
        augmented,
        hits,
        state.get("personal", False),
        state.get("use_llm", True),
        intent=state.get("intent", "overview"),
    )
    if mode == "no_answer" or not answer_text or not answer_text.strip():
        # LLM couldn't ground on what we fetched; try the web before NO_SOURCE.
        state["hits"] = []
        _trace(state, "ground -> no_answer, deferring to web_fallback")
        state["done"] = False
        state["_defer_to_web"] = True  # internal marker
        return state

    state["answer"] = answer_text.strip()
    state["sources"] = [
        {"n": i, "title": h["chunk"]["title"], "url": h["chunk"]["url"]}
        for i, h in enumerate(hits, start=1)
    ]
    state["mode"] = mode
    # Keep the reference_source set by tool_selector; it already names the KB.
    state["done"] = True
    _trace(state, f"ground -> {mode}")
    return state


# ------------------------------------------------------------- graph assembly

def _after_filter(state: GraphState) -> str:
    return "ground" if state.get("hits") else "web_fallback"


def _after_ground(state: GraphState) -> str:
    # Second chance: if ground deferred, reach for the web.
    return "web_fallback" if state.pop("_defer_to_web", False) else "end"


def _after_safety(state: GraphState) -> str:
    return "end" if state.get("done") else "continue"


def _after_scope(state: GraphState) -> str:
    return "end" if state.get("done") else "continue"


def _build_graph():
    from langgraph.graph import END, StateGraph

    g = StateGraph(GraphState)
    g.add_node("safety", node_safety)
    g.add_node("scope", node_scope)
    g.add_node("classify", node_classify)
    g.add_node("tool_selector", node_tool_selector)
    g.add_node("retrieve", node_retrieve)
    g.add_node("filter_hits", node_filter_hits)
    g.add_node("ground", node_ground)
    g.add_node("web_fallback", node_web_fallback)

    g.set_entry_point("safety")
    g.add_conditional_edges("safety", _after_safety, {"continue": "scope", "end": END})
    g.add_conditional_edges("scope", _after_scope, {"continue": "classify", "end": END})
    g.add_edge("classify", "tool_selector")
    g.add_edge("tool_selector", "retrieve")
    g.add_edge("retrieve", "filter_hits")
    g.add_conditional_edges(
        "filter_hits",
        _after_filter,
        {"ground": "ground", "web_fallback": "web_fallback"},
    )
    g.add_conditional_edges(
        "ground",
        _after_ground,
        {"web_fallback": "web_fallback", "end": END},
    )
    g.add_edge("web_fallback", END)
    return g.compile()


_GRAPH: Any = None


def _graph_instance():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _build_graph()
    return _GRAPH


def is_available() -> bool:
    """Return True when langgraph can be imported and the graph builds."""
    try:
        _graph_instance()
        return True
    except Exception:
        logger.exception("LangGraph is not available")
        return False


# --------------------------------------------------------------- public API

def run_graph(session_id: str, message: str, use_llm: bool = True) -> dict:
    """Run one info-mode turn through the graph and return the reply dict.

    Uses the existing session store for conversation history. Caller is
    responsible for appending the user message + assistant answer to the
    transcript after the reply is built.
    """
    sess = get_session(session_id)

    initial: GraphState = {
        "session_id": sess.session_id,
        "question": message,
        "use_llm": use_llm,
        "history": list(getattr(sess, "recent_turns", []) or []),
        "trace": [],
        "tools_tried": [],
    }

    try:
        final = _graph_instance().invoke(initial)
    except Exception:
        logger.exception("LangGraph invocation failed")
        return {
            "session_id": sess.session_id,
            "mode": "no_source",
            "answer": NO_SOURCE,
            "sources": [],
            "attribution": ATTRIBUTION,
            "disclaimer": DISCLAIMER,
            "red_flags": [],
            "tools_tried": [],
            "reference_source": None,
            "trace": ["graph: invocation failed"],
            "orchestrator": "graph-failed",
        }

    # Rolling transcript is maintained by the caller (agent._reply) so the
    # graph path and the legacy path share one source of truth.

    return {
        "session_id": sess.session_id,
        "mode": final.get("mode", "no_source"),
        "answer": final.get("answer", NO_SOURCE),
        "sources": final.get("sources", []),
        "risk": final.get("risk"),
        "next_step": final.get("next_step"),
        "red_flags": final.get("red_flags", []),
        "tools_tried": final.get("tools_tried", []),
        "reference_source": final.get("reference_source"),
        "intent": final.get("intent"),
        "topic": final.get("topic"),
        "trace": final.get("trace", []),
        "attribution": ATTRIBUTION,
        "disclaimer": DISCLAIMER,
        "orchestrator": "graph",
    }
