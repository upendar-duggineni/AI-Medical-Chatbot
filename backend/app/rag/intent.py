"""Intent classifier for info-mode questions.

The agent uses this to decide whether to answer the user's question directly
or first ask one short scoping question.

  overview       - "what is X", bare topic
  symptoms       - "signs of X", "how do I know"
  causes         - "why does X happen", "what causes X"
  treatment      - "how is X treated", "cure for X"
  prevention     - "how to avoid X", "vaccine for X"
  when_to_worry  - "is X dangerous", "when to see a doctor"
  self_care      - "home remedy", "manage at home"
  ambiguous      - no high-confidence trigger

The rules classifier is deterministic and free. When it returns "ambiguous"
and GEMINI_API_KEY is configured, a tiny Gemini call is used as a fallback;
on any error it silently keeps "ambiguous".
"""
import logging
import os
import re

from ..core.system_prompt import INTENT_BUDGETS, INTENT_CLASSIFIER_PROMPT

logger = logging.getLogger("rag.intent")

# Order matters: the first matching intent wins when a question carries words
# from multiple categories (e.g. "signs and treatment of X" -> symptoms first).
_INTENT_TRIGGERS: list[tuple[str, re.Pattern]] = [
    (
        "when_to_worry",
        re.compile(
            r"\b(when (?:to|should i|do i) (?:see|visit|go to)|"
            r"when (?:is|does) [a-z ]{1,20}(?:serious|dangerous|urgent|emergency)|"
            r"red flags?|warning signs?|"
            r"(?:is|are) (?:it|this|these|they) (?:serious|dangerous|urgent|"
            r"an emergency|life[- ]threatening)|"
            r"should i (?:go to|visit) (?:the )?(?:er|hospital|a&e|emergency))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "symptoms",
        re.compile(
            r"\b(symptoms?|signs? of|how (?:do|would|can) i (?:know|tell)|"
            r"how to (?:know|tell|recognize|recognise|identify)|"
            r"what (?:does|do) [a-z ]{1,25}(?:feel|look) like|"
            r"warning signs?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prevention",
        re.compile(
            r"\b(prevent|prevention|avoid(?:ing)?|how (?:not )?to (?:get|catch)|"
            r"reduce (?:the )?risk|vaccine for|vaccination for|"
            r"protect (?:myself|yourself|against)|stop getting)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_care",
        re.compile(
            r"\b(home remed(?:y|ies)|at home|home treatment|home care|"
            r"without medicine|without (?:a )?doctor|natural remed(?:y|ies)|"
            r"manage(?:ment)? at home|self[- ]care)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "treatment",
        re.compile(
            r"\b(treatment|treat|how (?:is|are) [a-z ]{1,25}treated|"
            r"how (?:do|does) (?:you|one|i) treat|cure for|cured?|"
            r"medicine for|medication for|drugs? for|therapy for|"
            r"management of|how to (?:treat|cure|manage))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "causes",
        re.compile(
            r"\b(causes?|caused by|why (?:does|do|is|are) [a-z ]{1,30}"
            r"(?:happen|occur|get|develop|caused)|"
            r"risk factors?|how (?:do|does) (?:people|someone|you) get|"
            r"reason for|reasons for|what (?:leads to|triggers?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "overview",
        re.compile(
            r"\b(what (?:is|are)|tell me about|explain|define|"
            r"what does [a-z ]{1,30} mean|describe)\b",
            re.IGNORECASE,
        ),
    ),
]

# Phrases to strip when extracting the topic from the question.
_TOPIC_STRIPPERS: list[re.Pattern] = [
    re.compile(
        r"\b(what (?:is|are|does|do)|tell me about|explain|describe|define|"
        r"symptoms? of|signs? of|how (?:do|would|can) i (?:know|tell)|"
        r"how (?:is|are) [a-z ]{0,10}treated|how (?:to|do you|does one) "
        r"(?:treat|cure|prevent|manage|avoid)|"
        r"causes? of|caused by|why (?:does|do|is|are)|how (?:do|does) (?:people|you) get|"
        r"treatment (?:for|of)|cure for|medicine for|medication for|"
        r"prevent(?:ion of)?|avoid(?:ing)?|vaccine for|vaccination for|"
        r"home remed(?:y|ies) for|at home for|"
        r"when (?:to|should i) (?:see|visit)|red flags? for|warning signs? for|"
        r"is it (?:serious|dangerous|urgent))\b",
        re.IGNORECASE,
    ),
    re.compile(r"[?.!,;:]", re.IGNORECASE),
    re.compile(
        r"\b(the|a|an|this|that|please|can you|could you|i want to know|"
        r"i'd like to know|i would like to know|tell|me|about)\b",
        re.IGNORECASE,
    ),
]

_WS = re.compile(r"\s+")


def _extract_topic(question: str) -> str | None:
    """Pull the condition/medicine name out of the question.

    Very light: strip intent and filler phrases, keep what's left. Returns
    None if nothing meaningful remains.
    """
    text = question or ""
    for stripper in _TOPIC_STRIPPERS:
        text = stripper.sub(" ", text)
    text = _WS.sub(" ", text).strip(" -")
    # One or two words that are all stopwords is not a topic.
    if not text or len(text) < 3:
        return None
    return text[:80]


_ALLOWED_INTENTS = set(INTENT_BUDGETS) | {"ambiguous"}


def _llm_classify(question: str) -> str | None:
    """Ask Gemini to pick an intent id. Returns None if unavailable or invalid."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    if os.getenv("RAG_LLM_INTENT", "true").lower() in {"0", "false", "no", "off"}:
        return None
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None

    try:
        client = genai.Client(api_key=api_key)
    except Exception:
        logger.exception("intent: could not create Gemini client")
        return None

    try:
        from .answer import _model_candidates, _try_next_model
    except Exception:
        return None

    config = types.GenerateContentConfig(
        system_instruction=INTENT_CLASSIFIER_PROMPT,
        temperature=0.0,
        max_output_tokens=8,
    )

    for model in _model_candidates():
        try:
            response = client.models.generate_content(
                model=model,
                contents=f"User question: {question}",
                config=config,
            )
            text = (getattr(response, "text", "") or "").strip().lower()
            text = re.sub(r"[^a-z_]", "", text)
            if text in _ALLOWED_INTENTS and text != "ambiguous":
                return text
            return None
        except Exception as exc:
            logger.warning("intent: Gemini model %s failed: %s", model, str(exc)[:200])
            if not _try_next_model(exc):
                return None
    return None


def classify_intent(
    question: str,
    prior_intent: str | None = None,
    use_llm: bool = True,
) -> dict:
    """Classify the user's info question.

    Returns {"intent", "topic", "confidence", "source"}.
      intent     - one of INTENT_BUDGETS keys, or "ambiguous"
      topic      - best-effort topic string, or None
      confidence - "high" if a trigger matched, "low" otherwise
      source     - "rules" or "llm"
    """
    q = (question or "").strip()
    topic = _extract_topic(q)

    # If the user already picked an aspect in a prior turn and now asks a
    # follow-up that doesn't itself carry an intent trigger, keep the prior.
    if prior_intent and prior_intent in INTENT_BUDGETS:
        for intent, pattern in _INTENT_TRIGGERS:
            if pattern.search(q):
                return {
                    "intent": intent,
                    "topic": topic,
                    "confidence": "high",
                    "source": "rules",
                }
        return {
            "intent": prior_intent,
            "topic": topic,
            "confidence": "high",
            "source": "rules",
        }

    for intent, pattern in _INTENT_TRIGGERS:
        if pattern.search(q):
            return {
                "intent": intent,
                "topic": topic,
                "confidence": "high",
                "source": "rules",
            }

    # Rules missed. Try the LLM fallback before giving up to ambiguous.
    if use_llm:
        llm_intent = _llm_classify(q)
        if llm_intent:
            return {
                "intent": llm_intent,
                "topic": topic,
                "confidence": "high",
                "source": "llm",
            }

    return {
        "intent": "ambiguous",
        "topic": topic,
        "confidence": "low",
        "source": "rules",
    }


# Chip replies: the user may type the chip label back as a message.
_CHIP_REPLIES: dict[str, str] = {
    "symptoms": "symptoms",
    "signs": "symptoms",
    "causes": "causes",
    "cause": "causes",
    "treatment": "treatment",
    "treat": "treatment",
    "cure": "treatment",
    "prevention": "prevention",
    "prevent": "prevention",
    "when to worry": "when_to_worry",
    "when to see a doctor": "when_to_worry",
    "red flags": "when_to_worry",
    "self care": "self_care",
    "self-care": "self_care",
    "home remedy": "self_care",
    "home remedies": "self_care",
    "overview": "overview",
    "summary": "overview",
    "just a summary": "overview",
    "general": "overview",
}


def match_chip_reply(message: str) -> str | None:
    """Return the intent if the message is a bare chip reply, else None."""
    m = (message or "").strip().lower().strip(" .?!,;:")
    if not m or len(m) > 30:
        return None
    return _CHIP_REPLIES.get(m)
