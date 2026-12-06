"""Lightweight query rewriter that turns informal user text into clinical search terms.

Uses Gemini when available. Falls back to the original query if Gemini is down, the
rewrite is too long, or it looks substantively different (hallucinated symptoms).

Disabled unless RAG_QUERY_REWRITE=true to keep behaviour predictable in tests.
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache

logger = logging.getLogger("rag.query_rewriter")

PROMPT = (
    "You rewrite patient wording into a short clinical search query for MedlinePlus.\n"
    "Rules:\n"
    "- Keep it to 2-10 words.\n"
    "- Preserve every symptom the user mentioned; don't add new ones.\n"
    "- Use common clinical terms (e.g. 'headache' not 'head-pounding').\n"
    "- Drop fillers (pronouns, timeframes, severity words) unless they ARE the whole query.\n"
    "- Output the rewritten query only, no quotes or explanations.\n"
)


@lru_cache(maxsize=1)
def is_enabled() -> bool:
    return os.getenv("RAG_QUERY_REWRITE", "false").strip().lower() == "true"


def _looks_hallucinated(original: str, rewritten: str) -> bool:
    """Guard against the LLM inventing unrelated symptoms."""
    original_tokens = set(re.findall(r"[a-z]{4,}", original.lower()))
    rewritten_tokens = set(re.findall(r"[a-z]{4,}", rewritten.lower()))
    if not original_tokens or not rewritten_tokens:
        return False
    overlap = len(original_tokens & rewritten_tokens)
    # If no 4+ letter word survives, the rewrite probably drifted from the user's intent.
    return overlap == 0 and len(rewritten_tokens) > 2


def rewrite(question: str) -> tuple[str, str | None]:
    """Return (query_to_use, rewrite_trace).

    rewrite_trace is None if no rewrite was attempted or it was rejected; otherwise it
    holds a short description for the agent trace.
    """
    if not is_enabled():
        return question, None

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or len(question.strip()) < 6:
        return question, None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        resp = client.models.generate_content(
            model=model_name,
            contents=[types.Content(role="user", parts=[types.Part(text=f"User: {question}\n\nClinical search query:")])],
            config=types.GenerateContentConfig(
                system_instruction=PROMPT,
                temperature=0.0,
                max_output_tokens=40,
            ),
        )
        rewritten = (getattr(resp, "text", None) or "").strip().strip('"').strip("'")
    except Exception as exc:
        logger.warning("Query rewrite failed: %s", str(exc)[:200])
        return question, None

    if not rewritten or len(rewritten) < 2 or len(rewritten) > 160:
        return question, None
    if _looks_hallucinated(question, rewritten):
        logger.info("Query rewrite looked hallucinated; keeping original: %r -> %r", question, rewritten)
        return question, None
    if rewritten.lower() == question.lower():
        return question, None

    return rewritten, f"query_rewrite: {question!r} -> {rewritten!r}"
