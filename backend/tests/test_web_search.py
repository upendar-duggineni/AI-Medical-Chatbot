"""Tests for the Phase 10 trusted-domain web search fallback."""
from __future__ import annotations

import os

import pytest

from app.rag import pipeline, web_search


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    """Keep each test independent of ambient env state."""
    for var in (
        "ENABLE_WEB_SEARCH",
        "WEB_SEARCH_PROVIDER",
        "TAVILY_API_KEY",
        "WEB_SEARCH_TRUSTED_DOMAINS",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


# ---------------------------------------------------------------- allow-list

def test_is_trusted_accepts_allow_listed_domain():
    allow = web_search.DEFAULT_TRUSTED_DOMAINS
    assert web_search._is_trusted("https://medlineplus.gov/foo", allow)
    assert web_search._is_trusted("https://www.who.int/bar", allow)
    assert web_search._is_trusted("https://nhp.gov.in/health", allow)


def test_is_trusted_rejects_unlisted_domain():
    allow = web_search.DEFAULT_TRUSTED_DOMAINS
    assert not web_search._is_trusted("https://randomblog.example", allow)
    assert not web_search._is_trusted("https://cure-all-with-herbs.com/x", allow)
    assert not web_search._is_trusted("not-a-url", allow)


def test_trusted_domains_env_override(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_TRUSTED_DOMAINS", "example.gov, foo.edu ")
    assert web_search._trusted_domains() == ("example.gov", "foo.edu")


# ---------------------------------------------------------------- provider selection

def test_provider_auto_without_tavily_key_returns_duckduckgo():
    assert web_search._provider() == "duckduckgo"


def test_provider_auto_with_tavily_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    assert web_search._provider() == "tavily"


def test_provider_tavily_requires_key(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "tavily")
    assert web_search._provider() == "none"


# ---------------------------------------------------------------- search output

def test_search_empty_query_returns_empty():
    assert web_search.search("") == []
    assert web_search.search("   ") == []


def test_search_filters_untrusted_domains(monkeypatch):
    """Untrusted-domain results from the provider are dropped."""
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    def fake_tavily(query, k, allow):
        # Simulate shaped hits coming out of _shape_hits using our helper.
        raw = [
            {"url": "https://randomblog.example/post", "title": "No",
             "content": "untrusted snippet"},
            {"url": "https://medlineplus.gov/dengue", "title": "Dengue",
             "content": "Dengue is spread by mosquitoes..."},
        ]
        return web_search._shape_hits(
            raw, k, allow,
            key_url="url", key_title="title", key_text="content",
        )

    monkeypatch.setattr(web_search, "_tavily_search", fake_tavily)

    hits = web_search.search("dengue symptoms", k=3)
    assert len(hits) == 1
    assert hits[0]["chunk"]["url"] == "https://medlineplus.gov/dengue"
    assert hits[0]["chunk"]["source"] == "web-medlineplus.gov"
    assert hits[0]["retrieval_methods"] == ["web"]


def test_shape_hits_skips_items_missing_text():
    hits = web_search._shape_hits(
        [{"url": "https://who.int/a", "title": "A", "content": ""}],
        k=3,
        allow=web_search.DEFAULT_TRUSTED_DOMAINS,
        key_url="url",
        key_title="title",
        key_text="content",
    )
    assert hits == []


# ---------------------------------------------------------------- pipeline integration

def test_web_search_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "false")
    assert pipeline._web_search_answer(
        "random obscure query", intent="overview", personal=False, use_llm=True,
    ) is None


def test_web_search_empty_hits_returns_none(monkeypatch):
    monkeypatch.setattr(web_search, "search", lambda q, k=5: [])
    result = pipeline._web_search_answer(
        "random obscure query", intent="overview", personal=False, use_llm=True,
    )
    assert result is None


def test_web_search_answer_uses_llm_grounding(monkeypatch):
    """When hits come back, we call generate() and shape sources like RAG."""
    sample_hits = [
        {
            "chunk": {
                "title": "Dengue fact sheet",
                "url": "https://www.who.int/news-room/fact-sheets/detail/dengue",
                "text": "Dengue is a mosquito-borne viral infection...",
                "source": "web-who.int",
            },
            "score": 0.9,
            "coverage": 1.0,
            "retrieval_methods": ["web"],
        }
    ]
    monkeypatch.setattr(web_search, "search", lambda q, k=5: sample_hits)
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda q, hits, personal, use_llm, intent: (
            "Dengue is a viral illness spread by mosquitoes [1].",
            "grounded",
        ),
    )

    out = pipeline._web_search_answer(
        "what is dengue", intent="overview", personal=False, use_llm=True,
    )
    assert out is not None
    answer, sources = out
    assert "mosquito" in answer.lower()
    assert sources == [
        {"n": 1, "title": "Dengue fact sheet",
         "url": "https://www.who.int/news-room/fact-sheets/detail/dengue"}
    ]


def test_web_search_answer_ignores_no_answer(monkeypatch):
    """A no_answer from generate() should make the fallback bail."""
    sample_hits = [
        {
            "chunk": {
                "title": "x",
                "url": "https://cdc.gov/x",
                "text": "something",
                "source": "web-cdc.gov",
            },
            "score": 0.5,
            "coverage": 1.0,
            "retrieval_methods": ["web"],
        }
    ]
    monkeypatch.setattr(web_search, "search", lambda q, k=5: sample_hits)
    monkeypatch.setattr(
        pipeline,
        "generate",
        lambda *a, **kw: ("", "no_answer"),
    )
    assert pipeline._web_search_answer(
        "x", intent="overview", personal=False, use_llm=True,
    ) is None
