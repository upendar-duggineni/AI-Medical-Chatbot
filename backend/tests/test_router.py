"""Drug/disease query router — mocks RxNorm, zero network."""
from __future__ import annotations

import httpx
import pytest

from app.rag.drugs import router as drug_router


def _rxnorm_client(known_drugs: dict[str, str]):
    """known_drugs: {lowercase_name: rxcui}. Everything else misses.
    The ingredient returned by /related.json is derived from known_drugs itself
    so router.drugs[i].ingredient matches the queried name.
    """
    rxcui_to_name = {rxcui: name for name, rxcui in known_drugs.items()}

    def handler(request):
        path = request.url.path
        if path.endswith("/rxcui.json"):
            name = request.url.params.get("name", "").lower()
            rxcui = known_drugs.get(name)
            if rxcui:
                return httpx.Response(
                    200, json={"idGroup": {"name": name, "rxnormId": [rxcui]}}
                )
            return httpx.Response(200, json={"idGroup": {"rxnormId": []}})
        if path.endswith("/approximateTerm.json"):
            return httpx.Response(200, json={"approximateGroup": {"candidate": []}})
        if path.endswith("/related.json"):
            rxcui = path.split("/")[-2]
            ingredient = rxcui_to_name.get(rxcui, rxcui)
            return httpx.Response(
                200,
                json={
                    "relatedGroup": {
                        "conceptGroup": [
                            {
                                "tty": "IN",
                                "conceptProperties": [{"name": ingredient}],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404, json={})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUG_CACHE_DIR", str(tmp_path / "drug_cache"))
    # Keep the disease namespace deterministic regardless of .env on the host
    monkeypatch.setenv("PINECONE_NAMESPACE", "")
    from app.core.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class TestRouteKinds:
    def test_pure_drug_query(self, cache_dir):
        with _rxnorm_client({"tylenol": "202433"}) as c:
            route = drug_router.route_query("Tylenol dosage", client=c)
        assert route.kind == "drug"
        assert any(d.rxcui == "202433" for d in route.drugs)
        assert "medlineplus-drugs" in route.namespaces
        assert "dailymed-labels" in route.namespaces

    def test_pure_disease_query(self, cache_dir):
        # "dengue" counts as India context (regional disease), so the WHO
        # fact-sheet namespace is appended in front of the disease namespace.
        with _rxnorm_client({}) as c:
            route = drug_router.route_query("What is dengue?", client=c)
        assert route.kind == "disease"
        assert route.drugs == []
        assert "" in route.namespaces  # disease namespace retained
        assert any("who-factsheets" in ns for ns in route.namespaces)

    def test_pure_disease_query_no_india_context(self, cache_dir):
        with _rxnorm_client({}) as c:
            route = drug_router.route_query("What causes a sore throat?", client=c)
        assert route.kind == "disease"
        assert route.namespaces == [""]  # neutral query: disease namespace only

    def test_mixed_query(self, cache_dir):
        with _rxnorm_client({"paracetamol": "161"}) as c:
            route = drug_router.route_query(
                "I have a headache, is paracetamol safe?", client=c
            )
        assert route.kind == "mixed"
        assert any(d.ingredient == "paracetamol" for d in route.drugs)
        assert "medlineplus-drugs" in route.namespaces
        assert "" in route.namespaces  # disease namespace retained

    def test_drug_vocabulary_without_known_name(self, cache_dir):
        """User mentions 'medication' but no resolvable name."""
        with _rxnorm_client({}) as c:
            route = drug_router.route_query("best medication for my sinus pain", client=c)
        # 'pain' and 'sinus' are disease-ish too → mixed
        assert route.kind == "mixed"
        assert "medlineplus-drugs" in route.namespaces


class TestDisablement:
    def test_disabled_flag_forces_disease_only(self, cache_dir, monkeypatch):
        monkeypatch.setenv("ENABLE_DRUG_RAG", "false")
        from app.core.config import get_settings
        get_settings.cache_clear()
        with _rxnorm_client({"tylenol": "202433"}) as c:
            route = drug_router.route_query("Tylenol dosage", client=c)
        assert route.kind == "disease"
        assert route.drugs == []


class TestEmptyQuery:
    def test_blank_query_routes_to_disease_namespace(self, cache_dir):
        route = drug_router.route_query("")
        assert route.kind == "disease"
