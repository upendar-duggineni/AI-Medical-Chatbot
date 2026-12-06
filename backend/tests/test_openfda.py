"""openFDA client — mocked, zero network."""
from __future__ import annotations

import httpx

from app.rag.drugs import openfda


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


class TestRecalls:
    def test_normalizes_recall_entries(self):
        def handler(request):
            assert "enforcement.json" in request.url.path
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "recall_number": "D-123-2025",
                            "status": "Ongoing",
                            "classification": "Class II",
                            "reason_for_recall": "Mislabeling",
                            "product_description": "metformin HCl 500 mg tablets",
                            "recall_initiation_date": "20250101",
                            "state": "NJ",
                            "country": "United States",
                        }
                    ]
                },
            )

        with _client(handler) as c:
            result = openfda.get_recalls("metformin", client=c)
        assert result.source == "recall"
        assert len(result.items) == 1
        assert result.items[0]["classification"] == "Class II"
        assert result.items[0]["reason"] == "Mislabeling"
        assert not result.rate_limited

    def test_404_becomes_empty_items(self):
        def handler(request):
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})

        with _client(handler) as c:
            result = openfda.get_recalls("metformin", client=c)
        assert result.items == []
        assert result.error is None

    def test_429_sets_rate_limited(self):
        def handler(request):
            return httpx.Response(429, json={"error": "too many"})

        with _client(handler) as c:
            result = openfda.get_recalls("metformin", client=c)
        assert result.rate_limited is True
        assert result.items == []

    def test_empty_name_short_circuits(self):
        """No network call when the drug name is blank."""

        def boom(request):
            raise AssertionError("network should not be called")

        with _client(boom) as c:
            result = openfda.get_recalls("", client=c)
        assert result.items == []


class TestAdverseEvents:
    def test_pulls_reactions_from_patient_block(self):
        def handler(request):
            assert "event.json" in request.url.path
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "safetyreportid": "US-FDA-XYZ-42",
                            "receivedate": "20240912",
                            "serious": "1",
                            "patient": {
                                "reaction": [
                                    {"reactionmeddrapt": "Nausea"},
                                    {"reactionmeddrapt": "Dizziness"},
                                ]
                            },
                        }
                    ]
                },
            )

        with _client(handler) as c:
            result = openfda.get_adverse_events("metformin", client=c)
        assert len(result.items) == 1
        item = result.items[0]
        assert item["serious"] is True
        assert item["reactions"] == ["Nausea", "Dizziness"]

    def test_limit_passed_through(self):
        seen = {}

        def handler(request):
            seen["limit"] = request.url.params.get("limit")
            return httpx.Response(200, json={"results": []})

        with _client(handler) as c:
            openfda.get_adverse_events("metformin", limit=3, client=c)
        assert seen["limit"] == "3"
