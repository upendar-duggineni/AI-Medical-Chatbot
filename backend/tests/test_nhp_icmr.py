"""Tests for the Phase 12 NHP India + ICMR knowledge sources."""
from __future__ import annotations

import pytest

from app.india import icmr, nhp
from app.rag import graph as graph_mod


# ---------------------------------------------------------------- NHP search

def test_nhp_search_finds_dengue():
    hits = nhp.search("dengue", k=3)
    assert hits, "NHP search should find a dengue entry"
    top = hits[0]
    assert top["chunk"]["title"].lower().startswith("dengue")
    assert top["chunk"]["url"].startswith("https://www.nhp.gov.in/")
    assert top["chunk"]["source"] == "nhp-india"
    assert top["coverage"] == 1.0
    assert "aedes" in top["chunk"]["text"].lower()


def test_nhp_search_resolves_aliases():
    """Users often say 'loose motions' not 'diarrhoea'."""
    hits = nhp.search("my child has loose motions", k=2)
    assert hits
    titles = {h["chunk"]["title"].lower() for h in hits}
    assert any("dehydration" in t or "diarrhoea" in t or "diarrhea" in t for t in titles)


def test_nhp_search_empty_query():
    assert nhp.search("", k=3) == []
    assert nhp.search("   ", k=3) == []


def test_nhp_search_unknown_topic_returns_empty():
    # No overlap with curated list — should return nothing.
    assert nhp.search("purely fictional xyzzy ailment", k=3) == []


# ---------------------------------------------------------------- ICMR search

def test_icmr_search_finds_diabetes_guideline():
    hits = icmr.search("diabetes guideline india", k=3)
    assert hits
    top = hits[0]
    assert "diabetes" in top["chunk"]["title"].lower()
    assert top["chunk"]["source"] == "icmr"
    assert top["chunk"]["url"].startswith("http")
    # India-specific BMI cutoff should be in the summary.
    assert "23" in top["chunk"]["text"]


def test_icmr_search_amr_query():
    hits = icmr.search("antibiotic resistance", k=2)
    assert hits
    assert any("antimicrobial" in h["chunk"]["title"].lower() or "antibiotic" in h["chunk"]["title"].lower()
               for h in hits)


# ---------------------------------------------------------------- graph integration

@pytest.fixture
def new_session(request):
    return f"test-{request.node.name[:40].replace('_', '-')}0000"


def test_india_context_merges_nhp_and_icmr(monkeypatch, new_session):
    """A diabetes-in-India query should hit NHP (condition) + ICMR (guideline)."""
    import app.rag.drugs.router as drugs_router

    class _NoDrugsRoute:
        kind = "disease"
        drugs: list = []
        namespaces: list = []

    monkeypatch.setattr(drugs_router, "route_query", lambda q, **kw: _NoDrugsRoute())
    monkeypatch.setattr(drugs_router, "is_india_context", lambda q: True)

    # Primary RAG returns no local MedlinePlus hits — exposes the India sources path.
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: [])

    captured: dict = {}

    def _spy_generate(q, hits, personal, use_llm, intent):
        captured["hits"] = hits
        return "Diabetes care in India follows ICMR targets [1].", "grounded"

    monkeypatch.setattr(graph_mod, "generate", _spy_generate)

    result = graph_mod.run_graph(
        session_id=new_session,
        message="diabetes guideline india",
        use_llm=False,
    )

    # Tool tracking should list both India sources.
    assert "nhp-india" in result["tools_tried"]
    assert "icmr" in result["tools_tried"]
    # MedlinePlus returned no hits, so it should NOT be in tools_tried.
    assert "medlineplus" not in result["tools_tried"]

    # Reference label names NHP (and may name others).
    assert result["reference_source"]
    assert "NHP" in result["reference_source"]

    # Grounded hits include an NHP entry whose URL points at nhp.gov.in.
    urls = [h["chunk"]["url"] for h in captured.get("hits", [])]
    assert any("nhp.gov.in" in u for u in urls)
    assert any("icmr" in u.lower() or "mohfw" in u.lower() or "nin.res.in" in u.lower()
               for u in urls)


def test_india_context_without_matches_falls_through_cleanly(monkeypatch, new_session):
    """India context on an obscure topic: no NHP/ICMR match, no crash."""
    import app.rag.drugs.router as drugs_router

    class _NoDrugsRoute:
        kind = "disease"
        drugs: list = []
        namespaces: list = []

    monkeypatch.setattr(drugs_router, "route_query", lambda q, **kw: _NoDrugsRoute())
    monkeypatch.setattr(drugs_router, "is_india_context", lambda q: True)
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: [])
    monkeypatch.setattr(graph_mod, "_web_search_answer", lambda *a, **kw: None)

    result = graph_mod.run_graph(
        session_id=new_session,
        message="some obscure india-context ailment xyzzy",
        use_llm=False,
    )
    # NHP + ICMR gave nothing, web gave nothing — expect honest no_source.
    assert result["mode"] == "no_source"
    # Neither tool should be in tools_tried because neither returned hits.
    assert "nhp-india" not in result["tools_tried"]
    assert "icmr" not in result["tools_tried"]
