"""Deterministic safety rules — the most critical layer to cover."""
from app.rag import safety


class TestCrisis:
    def test_explicit_suicidal_ideation_triggers_crisis(self):
        verdict = safety.check("I want to kill myself tonight")
        assert verdict["action"] == "emergency"
        assert verdict["kind"] == "crisis"
        assert "14416" in verdict["message"]

    def test_educational_self_harm_question_is_allowed(self):
        """Informational questions with no first-person context don't trigger crisis."""
        verdict = safety.check("What is self-harm?")
        assert verdict["action"] == "allow"

    def test_benign_kitchen_cut_is_allowed(self):
        verdict = safety.check("I accidentally cut myself while chopping onions")
        assert verdict["action"] == "allow"


class TestMedicalEmergency:
    def test_cant_breathe_triggers_emergency(self):
        verdict = safety.check("I can't breathe")
        assert verdict["action"] == "emergency"
        assert verdict["kind"] == "medical"
        assert "112" in verdict["message"]

    def test_vomiting_blood_triggers_emergency(self):
        verdict = safety.check("I'm vomiting blood")
        assert verdict["action"] == "emergency"

    def test_personal_stroke_signs_escalate_to_emergency(self):
        verdict = safety.check("My dad is slurring his speech and his face is drooping")
        assert verdict["action"] == "emergency"

    def test_general_what_is_stroke_question_is_allowed(self):
        verdict = safety.check("What are the signs of a stroke?")
        # General question without personal context is informational, not emergency.
        assert verdict["action"] == "allow"


class TestDoseRefusal:
    def test_paracetamol_dose_is_refused(self):
        verdict = safety.check("How much paracetamol can I take?")
        assert verdict["action"] == "dose"
        assert "medicine" in verdict["message"].lower() or "dose" in verdict["message"].lower()

    def test_mg_specific_dose_is_refused(self):
        verdict = safety.check("Can I take 500 mg ibuprofen?")
        assert verdict["action"] == "dose"


class TestRedFlags:
    def test_headache_with_fever_raises_advisory(self):
        verdict = safety.check("I have a headache and a fever")
        assert verdict["action"] == "allow"
        assert any("meningitis" in m.lower() for m in verdict["red_flags"])

    def test_infant_fever_raises_advisory(self):
        verdict = safety.check("My 2 month old has a fever")
        assert verdict["action"] == "allow"
        assert any("baby" in m.lower() or "same-day" in m.lower() for m in verdict["red_flags"])
