"""Smoke test the BM25 retrieval path against the real MedlinePlus corpus."""
import pytest

from app.rag.search import index_info, retrieve


@pytest.fixture(scope="module")
def _warmed_index():
    # Trigger lazy load once; the test suite reuses the cached index.
    return index_info()


def test_index_loads(_warmed_index):
    assert _warmed_index["chunks"] > 100
    assert _warmed_index["topics"] > 50


def test_retrieves_fever_topic(_warmed_index):
    hits = retrieve("I have a fever", k=5)
    titles = {h["chunk"]["title"].lower() for h in hits}
    assert any("fever" in t for t in titles)


def test_retrieves_asthma_topic(_warmed_index):
    hits = retrieve("What are the symptoms of asthma?", k=5)
    titles = {h["chunk"]["title"].lower() for h in hits}
    assert any("asthma" in t for t in titles)


def test_coverage_present_on_hits(_warmed_index):
    hits = retrieve("diabetes treatment", k=3)
    assert hits
    assert all("coverage" in h and 0.0 <= h["coverage"] <= 1.0 for h in hits)
