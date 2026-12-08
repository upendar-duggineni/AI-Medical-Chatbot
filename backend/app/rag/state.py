"""Per-conversation state for the agent.

Kept in memory only (never written to disk or logged) and cleared after two hours
or when the server restarts.
"""
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

SESSION_TTL = 2 * 60 * 60
MAX_SESSIONS = 500
MAX_TURNS = 8  # rolling conversation window kept for the graph's context
_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def append_turn(state, role: str, content: str) -> None:
    """Append a message to the rolling transcript and trim to MAX_TURNS."""
    if not content:
        return
    role = "assistant" if role == "assistant" else "user"
    state.recent_turns.append({"role": role, "content": str(content)[:1500]})
    if len(state.recent_turns) > MAX_TURNS:
        del state.recent_turns[: len(state.recent_turns) - MAX_TURNS]


@dataclass
class SessionState:
    session_id: str
    user_messages: list = field(default_factory=list)  # last few user messages
    # Rolling transcript for conversation context in the LangGraph pipeline.
    # Each entry: {"role": "user"|"assistant", "content": str}. Capped at MAX_TURNS.
    recent_turns: list = field(default_factory=list)
    symptoms: list = field(default_factory=list)       # the user's own symptom descriptions
    duration: str | None = None
    duration_days: int | None = None
    severity: str | None = None                     # mild | moderate | severe
    age_group: str | None = None                    # infant | child | adult | older_adult
    followups_asked: int = 0
    awaiting: bool = False                             # waiting for the user's follow-up answer
    assessed: bool = False                             # an assessment was already given
    risk: str | None = None                         # self_care | see_doctor | see_doctor_soon | emergency
    flags_shown: set = field(default_factory=set)      # red-flag warnings already shown in this case
    pending_flags: list = field(default_factory=list)  # warnings to attach to the reply being built
    # Clarify-first fallback: when retrieval returns no good source, we ask the
    # user a focused follow-up instead of surrendering, then combine their reply
    # with the original query on the next turn.
    clarify_original: str | None = None
    clarify_attempts: int = 0
    # Intent-routing state for info questions. When the user names a topic but
    # not an aspect (symptoms/causes/...), we save the topic and ask which
    # aspect they want. Their reply fills pending_intent and we answer at that
    # scope.
    pending_topic: str | None = None
    pending_intent: str | None = None
    intent_offered: bool = False
    updated: float = field(default_factory=time.time)

    def reset_case(self):
        """Start a fresh symptom case (keeps recent messages for red-flag checks)."""
        self.symptoms, self.duration, self.duration_days = [], None, None
        self.severity, self.age_group, self.risk = None, None, None
        self.followups_asked, self.awaiting, self.assessed = 0, False, False
        self.flags_shown = set()
        self.clarify_original, self.clarify_attempts = None, 0
        self.pending_topic, self.pending_intent, self.intent_offered = None, None, False

    def public(self) -> dict:
        return {
            "symptoms": self.symptoms,
            "duration": self.duration,
            "severity": self.severity,
            "age_group": self.age_group,
            "followups_asked": self.followups_asked,
            "risk": self.risk,
            "pending_topic": self.pending_topic,
            "pending_intent": self.pending_intent,
        }


_SESSIONS: dict = {}
_LOCK = threading.Lock()


def get_session(session_id: str | None = None) -> SessionState:
    now = time.time()
    with _LOCK:
        for sid in [s for s, v in _SESSIONS.items() if now - v.updated > SESSION_TTL]:
            del _SESSIONS[sid]
        if len(_SESSIONS) >= MAX_SESSIONS:
            oldest = min(_SESSIONS, key=lambda s: _SESSIONS[s].updated)
            del _SESSIONS[oldest]
        if not session_id or not _ID.match(session_id):
            session_id = uuid.uuid4().hex
        state = _SESSIONS.get(session_id)
        if state is None:
            state = SessionState(session_id)
            _SESSIONS[session_id] = state
        state.updated = now
        return state
