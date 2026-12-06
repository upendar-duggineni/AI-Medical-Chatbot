"""RxNorm normalization — mocked, zero network."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.rag.drugs import rxnorm


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUG_CACHE_DIR", str(tmp_path / "drug_cache"))
    from app.core.config import get_settings
    get_settings.cache_clear()
    yield tmp_path / "drug_cache"
    get_settings.cache_clear()


def _transport(route):
    """Build an httpx MockTransport from a {path -> JSON} map."""

    def handler(request: httpx.Request) -> httpx.Response:
        for prefix, payload in route.items():
            if request.url.path.endswith(prefix) and request.url.params.get("name", request.url.params.get("term", "")).lower() in payload.get("_match_terms", {"":""}).get("values", [""]) if "_match_terms" in payload else True:
                body = {k: v for k, v in payload.items() if not k.startswith("_")}
                return httpx.Response(200, json=body)
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


def _client(route: dict[str, dict]) -> httpx.Client:
    """Simple MockTransport that matches by URL path suffix."""

    def handler(request: httpx.Request) -> httpx.Response:
        for suffix, payload in route.items():
            if request.url.path.endswith(suffix):
                return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"idGroup": {"name": "", "rxnormId": []}})

    return httpx.Client(transport=httpx.MockTransport(handler))


class TestExactLookup:
    def test_tylenol_resolves_to_acetaminophen(self, cache_dir):
        route = {
            "/rxcui.json": {"idGroup": {"name": "Tylenol", "rxnormId": ["202433"]}},
            "/rxcui/202433/related.json": {
                "relatedGroup": {
                    "conceptGroup": [
                        {"tty": "IN", "conceptProperties": [{"name": "acetaminophen"}]},
                        {"tty": "BN", "conceptProperties": [{"name": "Tylenol"}, {"name": "Panadol"}]},
                        {"tty": "SY", "conceptProperties": [{"name": "paracetamol"}]},
                    ]
                }
            },
        }
        with _client(route) as client:
            result = rxnorm.normalize("Tylenol", client=client)

        assert result.rxcui == "202433"
        assert result.ingredient == "acetaminophen"
        assert "Tylenol" in result.brand_names
        assert "paracetamol" in result.synonyms
        assert result.source == "exact"


class TestApproximateFallback:
    def test_typo_resolves_via_approximate(self, cache_dir):
        """Exact lookup misses; approximateTerm finds it."""

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/rxcui.json"):
                return httpx.Response(200, json={"idGroup": {"rxnormId": []}})
            if path.endswith("/approximateTerm.json"):
                return httpx.Response(
                    200,
                    json={
                        "approximateGroup": {
                            "candidate": [{"rxcui": "6809", "name": "metformin"}]
                        }
                    },
                )
            if path.endswith("/related.json"):
                return httpx.Response(
                    200,
                    json={
                        "relatedGroup": {
                            "conceptGroup": [
                                {"tty": "IN", "conceptProperties": [{"name": "metformin"}]}
                            ]
                        }
                    },
                )
            return httpx.Response(404, json={})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            result = rxnorm.normalize("mettformin", client=client)

        assert result.rxcui == "6809"
        assert result.ingredient == "metformin"
        assert result.source == "approximate"


class TestCache:
    def test_cached_result_short_circuits_network(self, cache_dir):
        route = {
            "/rxcui.json": {"idGroup": {"name": "metformin", "rxnormId": ["6809"]}},
            "/rxcui/6809/related.json": {
                "relatedGroup": {
                    "conceptGroup": [
                        {"tty": "IN", "conceptProperties": [{"name": "metformin"}]}
                    ]
                }
            },
        }
        with _client(route) as client:
            first = rxnorm.normalize("metformin", client=client)
        assert first.source == "exact"

        # Second call: any call to network should raise, proving cache is used.
        def boom(request):
            raise AssertionError(f"network should not be called: {request.url}")

        with httpx.Client(transport=httpx.MockTransport(boom)) as client:
            second = rxnorm.normalize("metformin", client=client)
        assert second.source == "cache"
        assert second.rxcui == "6809"


class TestMiss:
    def test_unknown_drug_returns_miss_result(self, cache_dir):
        def handler(request):
            if request.url.path.endswith("/rxcui.json"):
                return httpx.Response(200, json={"idGroup": {"rxnormId": []}})
            if request.url.path.endswith("/approximateTerm.json"):
                return httpx.Response(200, json={"approximateGroup": {"candidate": []}})
            return httpx.Response(404, json={})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            result = rxnorm.normalize("notarealdrug12345", client=client)
        assert result.rxcui is None
        assert result.source == "miss"
