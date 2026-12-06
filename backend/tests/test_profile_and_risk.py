"""Profile extraction + risk assessment — pure rule-based logic."""
from app.rag.state import SessionState
from app.rag.tools import apply_profile, assess_risk, extract_profile


class TestProfileExtraction:
    def test_duration_days_extracted(self):
        prof = extract_profile("I've had this for 3 days")
        assert prof["duration_days"] == 3
        assert "3 day" in prof["duration"].lower()

    def test_severity_severe(self):
        prof = extract_profile("The pain is unbearable")
        assert prof["severity"] == "severe"

    def test_severity_mild(self):
        prof = extract_profile("It's a mild headache")
        assert prof["severity"] == "mild"

    def test_age_months_infant(self):
        prof = extract_profile("my 2 months old baby")
        assert prof["age_group"] == "infant"

    def test_age_years_older_adult(self):
        prof = extract_profile("I'm 72 years old")
        assert prof["age_group"] == "older_adult"


class TestRiskAssessment:
    def _state(self, **overrides) -> SessionState:
        s = SessionState(session_id="test")
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    def test_defaults_to_self_care(self):
        risk = assess_risk(self._state())
        assert risk["level"] == "self_care"
        assert "see a doctor" in risk["next_step"].lower()

    def test_severe_escalates_to_see_doctor_soon(self):
        risk = assess_risk(self._state(severity="severe"))
        assert risk["level"] == "see_doctor_soon"
        assert risk["reasons"]

    def test_week_long_symptoms_trigger_see_doctor(self):
        risk = assess_risk(self._state(duration_days=10))
        assert risk["level"] in ("see_doctor", "see_doctor_soon")

    def test_older_adult_with_moderate_symptoms_escalates(self):
        risk = assess_risk(self._state(age_group="older_adult", severity="moderate"))
        assert risk["level"] == "see_doctor_soon"

    def test_infant_always_prompt(self):
        risk = assess_risk(self._state(age_group="infant"))
        assert risk["level"] == "see_doctor_soon"


class TestApplyProfile:
    def test_apply_only_valid_fields(self):
        s = SessionState(session_id="t")
        apply_profile(s, {"severity": "severe", "age_group": "adult", "duration": "3 days", "duration_days": 3})
        assert s.severity == "severe"
        assert s.age_group == "adult"
        assert s.duration_days == 3

    def test_none_does_not_overwrite(self):
        s = SessionState(session_id="t", severity="severe")
        apply_profile(s, {"severity": None})
        assert s.severity == "severe"
