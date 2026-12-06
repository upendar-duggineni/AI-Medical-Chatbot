"""Unified embedding provider: Gemini when configured, local MiniLM as fallback.

- `embed_texts(texts, task_type)` is batched; use "RETRIEVAL_DOCUMENT" at ingest time
  and "RETRIEVAL_QUERY" at query time so Gemini biases vectors correctly.
- `embed_query(text)` is a convenience over `embed_texts` that returns one unit-norm vector.
- `active_provider()` reports whether Gemini or MiniLM is in use, for logging + diagnostics.

Vectors are normalised, so cosine similarity == dot product. Pinecone indexes are created
with `metric="cosine"`, and the local fallback also uses dot-product scoring.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable
from functools import lru_cache
from typing import Literal

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger("services.embeddings")

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY"]

# Free-tier Gemini embedding limits are stringent (100 RPM); batches must stay small
# and each call needs to tolerate a 429 with retry-after.
_GEMINI_BATCH = 20
_GEMINI_MAX_RETRIES = 6
_GEMINI_DEFAULT_BACKOFF = 15  # seconds, used when 429 doesn't include a retryDelay


def active_provider() -> str:
    """Return 'gemini' when the key is set, else 'minilm'."""
    return "gemini" if get_settings().gemini_api_key else "minilm"


def embedding_dim() -> int:
    """Dimension of the currently selected provider."""
    return 768 if active_provider() == "gemini" else 384


# --------------------------------------------------------------- Gemini path
def _parse_retry_delay(message: str) -> float:
    """Pull the retryDelay from a 429 message, falling back to the default."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    if match:
        try:
            return min(60.0, float(match.group(1)) + 1.0)
        except ValueError:
            pass
    return _GEMINI_DEFAULT_BACKOFF


def _gemini_embed_with_retry(client, model: str, batch: list[str], task_type: TaskType, dim: int):
    """Call embed_content with explicit 429-aware retries."""
    from google.genai import types

    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=dim,
    )
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return client.models.embed_content(model=model, contents=batch, config=config)
        except Exception as exc:
            message = str(exc)
            if "429" not in message and "RESOURCE_EXHAUSTED" not in message:
                raise
            if attempt == _GEMINI_MAX_RETRIES - 1:
                raise
            delay = _parse_retry_delay(message)
            logger.warning("Gemini embed 429; sleeping %.1fs (attempt %d/%d)",
                           delay, attempt + 1, _GEMINI_MAX_RETRIES)
            time.sleep(delay)


def _embed_gemini(texts: list[str], task_type: TaskType) -> np.ndarray:
    from google import genai

    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key)
    out: list[list[float]] = []

    for start in range(0, len(texts), _GEMINI_BATCH):
        batch = texts[start : start + _GEMINI_BATCH]
        response = _gemini_embed_with_retry(
            client, settings.gemini_embedding_model, batch, task_type, settings.embedding_dim
        )
        for emb in response.embeddings:
            out.append(list(emb.values))

    arr = np.asarray(out, dtype=np.float32)
    # Normalise; Gemini embeddings are not guaranteed unit length.
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


# --------------------------------------------------------------- MiniLM path
@lru_cache(maxsize=1)
def _load_minilm():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def _embed_minilm(texts: list[str]) -> np.ndarray:
    model = _load_minilm()
    arr = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    return arr


# --------------------------------------------------------------- public API
def embed_texts(
    texts: Iterable[str],
    task_type: TaskType = "RETRIEVAL_DOCUMENT",
) -> np.ndarray:
    cleaned = [(t or "").strip() for t in texts]
    cleaned = [t for t in cleaned if t]
    if not cleaned:
        return np.zeros((0, embedding_dim()), dtype=np.float32)

    if active_provider() == "gemini":
        # Do NOT silently fall back to MiniLM: a different-dimension provider will
        # produce vectors that fail Pinecone upsert / query with a confusing error.
        # Let the real Gemini exception propagate so misconfigured models surface.
        return _embed_gemini(cleaned, task_type)

    return _embed_minilm(cleaned)


def embed_query(text: str) -> np.ndarray:
    """Embed a single query and return a 1-D unit-norm vector."""
    arr = embed_texts([text], task_type="RETRIEVAL_QUERY")
    if arr.shape[0] == 0:
        return np.zeros((embedding_dim(),), dtype=np.float32)
    return arr[0]
