"""Tests for the Phase 11 LangGraph orchestrator."""
from __future__ import annotations

import pytest

from app.rag import graph as graph_mod
from app.rag import pipeline as pipeline_mod


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("AGENT_ORCHESTRATOR", "TAVILY_API_KEY", "ENABLE_WEB_SEARCH"):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.fixture
def no_drug_route(monkeypatch):
    """Keep tool_selector on the MedlinePlus path by default."""
    import app.rag.drugs.router as drugs_router

    class _NoDrugsRoute:
        kind = "disease"
        drugs: list = []
        namespaces: list = []

    monkeypatch.setattr(drugs_router, "route_query", lambda q, **kw: _NoDrugsRoute())
    monkeypatch.setattr(drugs_router, "is_india_context", lambda q: False)


@pytest.fixture
def new_session(request):
    """Fresh session id for each test."""
    return f"test-{request.node.name[:40].replace('_', '-')}0000"


# ----------------------------------------------------------------- availability

def test_graph_is_available():
    assert graph_mod.is_available() is True


# ----------------------------------------------------------------- safety short-circuit

def test_emergency_question_short_circuits(new_session):
    """A clear emergency returns the emergency message without retrieval."""
    result = graph_mod.run_graph(
        session_id=new_session,
        message="I am having severe chest pain and can't breathe",
        use_llm=False,
    )
    assert result["mode"] == "emergency"
    assert result["reference_source"] == "Emergency protocol (rules)"
    assert result["tools_tried"] == []


def test_dose_refusal_short_circuits(new_session):
    """A dose question is refused before any retrieval runs."""
    result = graph_mod.run_graph(
        session_id=new_session,
        message="how many mg of paracetamol should my 3 year old take",
        use_llm=False,
    )
    assert result["mode"] == "dose_refused"
    assert result["reference_source"] == "Safety policy (rules)"


# ----------------------------------------------------------------- scope filter

def test_out_of_scope_short_circuits(new_session):
    result = graph_mod.run_graph(
        session_id=new_session,
        message="what is the weather today",
        use_llm=False,
    )
    assert result["mode"] == "out_of_scope"
    assert result["tools_tried"] == []


# ----------------------------------------------------------------- happy path

def test_happy_path_uses_medlineplus(monkeypatch, no_drug_route, new_session):
    """A grounded answer reports the KB in reference_source + records the tool."""
    sample_hits = [
        {
            "chunk": {
                "title": "Dengue",
                "url": "https://medlineplus.gov/dengue.html",
                "text": "Dengue is a viral disease spread by mosquitoes.",
                "source": "medlineplus",
            },
            "score": 1.0,
            "coverage": 0.9,
            "retrieval_methods": ["bm25"],
        }
    ]
    # Patch at graph_mod level: the node holds the imported reference there.
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: sample_hits)
    monkeypatch.setattr(
        graph_mod,
        "generate",
        lambda q, hits, personal, use_llm, intent: (
            "Dengue is spread by mosquitoes [1].",
            "grounded",
        ),
    )

    result = graph_mod.run_graph(
        session_id=new_session,
        message="what is dengue",
        use_llm=False,
    )
    assert result["mode"] == "grounded"
    assert "dengue" in result["answer"].lower()
    assert result["reference_source"] == "MedlinePlus (U.S. NLM)"
    assert "medlineplus" in result["tools_tried"]
    assert result["sources"][0]["url"] == "https://medlineplus.gov/dengue.html"
    assert result["orchestrator"] == "graph"


# ----------------------------------------------------------------- tool selector routes

def test_tool_selector_picks_india_sources_for_india_context(monkeypatch, new_session):
    """India context should route the retrieve step through NHP + ICMR."""
    import app.rag.drugs.router as drugs_router

    class _NoDrugsRoute:
        kind = "disease"
        drugs: list = []
        namespaces: list = []

    monkeypatch.setattr(drugs_router, "route_query", lambda q, **kw: _NoDrugsRoute())
    monkeypatch.setattr(drugs_router, "is_india_context", lambda q: True)
    # Force MedlinePlus retrieve empty so only India sources answer.
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: [])
    monkeypatch.setattr(
        graph_mod,
        "generate",
        lambda q, hits, personal, use_llm, intent: ("Dengue care per NHP [1].", "grounded"),
    )

    result = graph_mod.run_graph(
        session_id=new_session,
        message="dengue management in india",
        use_llm=False,
    )
    # Phase 12: India sources (NHP, ICMR) are the primary path for India context.
    assert "nhp-india" in result["tools_tried"]
    assert result["reference_source"]
    assert "NHP" in result["reference_source"]


def test_tool_selector_picks_drugs_for_medication_query(monkeypatch, new_session):
    """A query naming a drug should set the Drugs/DailyMed reference."""
    # Make the drug router confidently resolve a drug so the branch fires.
    import app.rag.drugs.router as drugs_router

    class _FakeDrug:
        ingredient = "metformin"
        query = "metformin"

    class _FakeRoute:
        kind = "drug"
        drugs = [_FakeDrug()]
        namespaces = []

    monkeypatch.setattr(drugs_router, "route_query", lambda q, **kw: _FakeRoute())
    monkeypatch.setattr(drugs_router, "is_india_context", lambda q: False)

    sample_hits = [
        {
            "chunk": {
                "title": "Metformin",
                "url": "https://medlineplus.gov/druginfo/meds/a696005.html",
                "text": "Metformin is used to treat type 2 diabetes.",
                "source": "medlineplus-drugs",
            },
            "score": 1.0,
            "coverage": 0.9,
            "retrieval_methods": ["semantic"],
        }
    ]
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: sample_hits)
    monkeypatch.setattr(
        graph_mod,
        "generate",
        lambda q, hits, personal, use_llm, intent: ("Metformin treats diabetes [1].", "grounded"),
    )

    result = graph_mod.run_graph(
        session_id=new_session,
        message="metformin side effects",
        use_llm=False,
    )
    assert "drugs" in result["tools_tried"]
    assert result["reference_source"] == "MedlinePlus Drugs + DailyMed (FDA)"


# ----------------------------------------------------------------- web fallback

def test_web_fallback_takes_over_when_rag_empty(monkeypatch, no_drug_route, new_session):
    """No local hits + web returns something → mode becomes web_search."""
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: [])
    monkeypatch.setattr(
        graph_mod,
        "_web_search_answer",
        lambda q, intent, personal, use_llm: (
            "Dengue is a mosquito-borne viral infection [1].",
            [{"n": 1, "title": "Dengue – WHO", "url": "https://www.who.int/dengue"}],
        ),
    )

    result = graph_mod.run_graph(
        session_id=new_session,
        message="dengue overview",
        use_llm=False,
    )
    assert result["mode"] == "web_search"
    assert result["reference_source"] == "Trusted web (allow-listed medical sites)"
    assert "web" in result["tools_tried"]
    assert result["sources"][0]["url"].startswith("https://www.who.int")


def test_both_empty_returns_no_source(monkeypatch, no_drug_route, new_session):
    """RAG empty AND web empty → honest NO_SOURCE answer, no fake sources."""
    monkeypatch.setattr(graph_mod, "_retrieve", lambda q, k=5, **kw: [])
    monkeypatch.setattr(graph_mod, "_web_search_answer", lambda *a, **kw: None)

    result = graph_mod.run_graph(
        session_id=new_session,
        message="some obscure medical topic nobody indexed",
        use_llm=False,
    )
    assert result["mode"] == "no_source"
    assert result["sources"] == []
    assert result["reference_source"] is None


# ----------------------------------------------------------------- conversation context

def test_history_is_threaded_into_prompt(monkeypatch, no_drug_route, new_session):
    """The grounding prompt should see the rolling transcript for follow-ups."""
    from app.rag.state import append_turn, get_session

    sess = get_session(new_session)
    append_turn(sess, "user", "what is dengue")
    append_turn(sess, "assistant", "Dengue is a mosquito-borne viral infection.")

    monkeypatch.setattr(
        graph_mod,
        "_retrieve",
        lambda q, k=5, **kw: [
            {
                "chunk": {
                    "title": "Dengue",
                    "url": "https://medlineplus.gov/dengue.html",
                    "text": "Prevention includes mosquito control.",
                    "source": "medlineplus",
                },
                "score": 1.0,
                "coverage": 0.8,
                "retrieval_methods": ["bm25"],
            }
        ],
    )

    captured = {}

    def _spy_generate(q, hits, personal, use_llm, intent):
        captured["prompt"] = q
        captured["intent"] = intent
        return "Prevent dengue by controlling mosquito breeding sites [1].", "grounded"

    monkeypatch.setattr(graph_mod, "generate", _spy_generate)

    result = graph_mod.run_graph(
        session_id=new_session,
        message="and prevention?",
        use_llm=False,
    )
    assert result["mode"] == "grounded"
    # Phase 11: prior turns appear in the augmented prompt.
    assert "Recent conversation" in captured["prompt"]
    assert "dengue" in captured["prompt"].lower()
    # Intent still classified correctly despite the elliptical follow-up.
    assert captured["intent"] in {"prevention", "overview"}
