"""India module tests — static data lookups + banned-drug + router integration."""
from __future__ import annotations

import pytest

from app.india import banned as india_banned
from app.india.data_loader import emergency_numbers, vaccination_schedule
from app.rag.drugs.router import is_india_context


class TestEmergencyNumbers:
    def test_has_unified_112(self):
        data = emergency_numbers()
        numbers = data.get("numbers") or []
        key_map = {n["key"]: n for n in numbers}
        assert "unified_emergency" in key_map
        assert key_map["unified_emergency"]["number"] == "112"

    def test_has_mental_health_line(self):
        numbers = emergency_numbers().get("numbers") or []
        keys = {n["key"] for n in numbers}
        assert "mental_health_crisis" in keys

    def test_all_numbers_are_free(self):
        for n in emergency_numbers().get("numbers") or []:
            assert n.get("free") is True


class TestVaccinationSchedule:
    def test_has_birth_entry(self):
        stages = vaccination_schedule().get("schedule") or []
        ages = [s["age"].lower() for s in stages]
        assert any("birth" in a for a in ages)

    def test_has_bcg_at_birth(self):
        stages = vaccination_schedule().get("schedule") or []
        birth = next(s for s in stages if "birth" in s["age"].lower())
        vaccine_names = {v["name"] for v in birth["vaccines"]}
        assert "BCG" in vaccine_names


class TestBannedDrugs:
    def test_rofecoxib_flagged(self):
        v = india_banned.check("rofecoxib")
        assert v["status"] == "banned_ingredient"
        assert v["name"] == "rofecoxib"

    def test_codeine_is_schedule_h1(self):
        v = india_banned.check("codeine")
        assert v["status"] == "schedule_h1"

    def test_metformin_is_ok(self):
        v = india_banned.check("metformin")
        assert v["status"] == "ok"

    def test_empty_name_is_ok(self):
        assert india_banned.check("")["status"] == "ok"
        assert india_banned.check("   ")["status"] == "ok"


class TestIndiaContext:
    @pytest.mark.parametrize(
        "query",
        [
            "I have dengue in India",
            "how do I apply for Ayushman Bharat?",
            "vaccination schedule in Hyderabad",
            "tele-manas helpline",
            "chikungunya symptoms",
            "kala-azar in Bihar",
            "call 112 for emergency",
        ],
    )
    def test_detects_india(self, query):
        assert is_india_context(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "what is tuberculosis",
            "side effects of metformin",
            "how is diabetes treated",
            "I have a headache",
        ],
    )
    def test_no_false_positives_on_neutral_queries(self, query):
        assert is_india_context(query) is False
