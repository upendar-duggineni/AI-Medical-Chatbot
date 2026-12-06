"""Semantic retrieval over MedlinePlus chunks.

- When Pinecone + Gemini are configured, queries hit the Pinecone index with a
  Gemini query embedding.
- Otherwise falls back to a local MiniLM numpy index (cached under
  `data/semantic_cache/`), exactly as before.

Lexical coverage from the BM25 index is attached to every hit so the pipeline's
evidence gate still runs.
"""
from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.services import embeddings as emb
from app.services import pinecone_client

from .corpus import build_chunks, load_topics
from .search import coverage_by_topic

logger = logging.getLogger("rag.semantic_search")

# Cache for the local MiniLM fallback. Not used when Pinecone is on.
CACHE_DIR = Path(os.getenv("SEMANTIC_CACHE_DIR", "data/semantic_cache"))
CACHE_FILE = CACHE_DIR / "semantic_index.npz"


# ---------------------------------------------------------------- local fallback
def _build_documents(chunks: list[dict]) -> list[str]:
    return [
        f"Title: {chunk['title']}\n"
        f"Aliases: {'; '.join(chunk.get('also_called', []))}\n"
        f"Content: {chunk['text']}"
        for chunk in chunks
    ]


def _cache_key(documents: list[str], provider: str) -> str:
    digest = hashlib.sha256()
    digest.update(provider.encode("utf-8"))
    for document in documents:
        digest.update(b"\0")
        digest.update(document.encode("utf-8"))
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _load_local_index():
    """Load (or build) the local MiniLM embedding matrix."""
    chunks = build_chunks(load_topics())
    if not chunks:
        raise ValueError("No medical chunks available for semantic search.")

    documents = _build_documents(chunks)
    provider = emb.active_provider()
    key = _cache_key(documents, provider)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists():
        try:
            with np.load(CACHE_FILE, allow_pickle=False) as cached:
                cached_key = str(cached["cache_key"].item())
                vectors = cached["embeddings"].astype(np.float32)
            if (
                cached_key == key
                and vectors.ndim == 2
                and vectors.shape[0] == len(chunks)
                and np.isfinite(vectors).all()
            ):
                logger.info("Loaded cached local semantic embeddings.")
                return chunks, vectors
            logger.info("Local semantic cache is outdated; rebuilding.")
        except (OSError, ValueError, KeyError, EOFError):
            logger.info("Local semantic cache is invalid; rebuilding.")

    logger.info("Building local semantic index for %d chunks...", len(chunks))
    vectors = emb.embed_texts(documents, task_type="RETRIEVAL_DOCUMENT")

    tmp = CACHE_DIR / "semantic_index.tmp.npz"
    np.savez_compressed(tmp, cache_key=np.array(key), embeddings=vectors)
    tmp.replace(CACHE_FILE)
    logger.info("Saved local embeddings to: %s", CACHE_FILE)
    return chunks, vectors


def _local_search(question: str, k: int) -> list[dict]:
    chunks, vectors = _load_local_index()
    query_vec = emb.embed_query(question)
    scores = vectors @ query_vec
    top_indices = np.argsort(scores)[::-1]

    lexical_coverage = coverage_by_topic(question, k=50)
    results: list[dict] = []
    seen_topics: set[str] = set()

    for idx in top_indices:
        chunk = chunks[int(idx)]
        topic = chunk.get("topic_id") or chunk.get("title") or ""
        topic_key = str(topic).strip().casefold()
        if not topic_key or topic_key in seen_topics:
            continue
        seen_topics.add(topic_key)
        results.append({
            "chunk": chunk,
            "score": round(float(scores[idx]), 4),
            "coverage": lexical_coverage.get(topic_key, 0.0),
            "retrieval_method": "semantic",
        })
        if len(results) >= k:
            break
    return results


# ---------------------------------------------------------------- Pinecone path
def _parse_matches(matches, lexical_coverage: dict[str, float], seen_topics: set[str]) -> list[dict]:
    """Normalize a Pinecone match list into our hit dict shape."""
    out: list[dict] = []
    for match in matches or []:
        meta = match.get("metadata") if isinstance(match, dict) else getattr(match, "metadata", {}) or {}
        score = match.get("score") if isinstance(match, dict) else getattr(match, "score", 0.0)

        title = str(meta.get("title") or "").strip()
        topic_id = str(meta.get("topic_id") or title).strip()
        topic_key = topic_id.casefold()
        if not topic_key or topic_key in seen_topics:
            continue
        seen_topics.add(topic_key)

        also_called = meta.get("also_called") or []
        if isinstance(also_called, str):
            also_called = [also_called]

        source = str(meta.get("source") or "").strip()
        chunk = {
            "topic_id": topic_id,
            "title": title,
            "url": str(meta.get("url") or ""),
            "text": str(meta.get("text") or ""),
            "also_called": list(also_called),
            # Carry the Pinecone source so the pipeline can tell drug vs. disease hits apart.
            "source": source,
        }
        out.append({
            "chunk": chunk,
            "score": round(float(score or 0.0), 4),
            "coverage": lexical_coverage.get(topic_key, 0.0),
            "retrieval_method": "semantic",
        })
    return out


def _pinecone_search(
    question: str,
    k: int,
    namespaces: list[str] | None = None,
) -> list[dict]:
    index = pinecone_client.get_index()
    query_vec = emb.embed_query(question).tolist()

    # Resolve which namespaces to query. Default to the disease namespace from config.
    if namespaces is None:
        namespaces = [get_settings().pinecone_namespace or ""]
    # De-duplicate while preserving caller-provided order.
    ordered: list[str] = []
    seen_ns: set[str] = set()
    for ns in namespaces:
        key = ns or ""
        if key in seen_ns:
            continue
        seen_ns.add(key)
        ordered.append(key)

    per_namespace_topk = max(k * 2, 10)
    lexical_coverage = coverage_by_topic(question, k=50)
    seen_topics: set[str] = set()
    merged: list[dict] = []

    for ns in ordered:
        kwargs = {
            "vector": query_vec,
            "top_k": per_namespace_topk,
            "include_metadata": True,
        }
        if ns:
            kwargs["namespace"] = ns
        response = index.query(**kwargs)
        matches = response.get("matches") if isinstance(response, dict) else getattr(response, "matches", [])
        merged.extend(_parse_matches(matches, lexical_coverage, seen_topics))

    merged.sort(key=lambda h: h.get("score") or 0.0, reverse=True)
    return merged[:k]


# ---------------------------------------------------------------- public API
def semantic_search(
    question: str,
    k: int = 5,
    *,
    namespaces: list[str] | None = None,
) -> list[dict]:
    """Return semantic hits with lexical coverage attached.

    When ``namespaces`` is supplied (e.g. from the drug router), query each
    namespace in turn and merge results by score. When omitted, the single
    configured disease namespace is used.
    """
    question = (question or "").strip()
    if not question or k <= 0:
        return []

    if get_settings().pinecone_enabled:
        try:
            return _pinecone_search(question, k, namespaces=namespaces)
        except Exception:
            logger.exception("Pinecone search failed; falling back to local MiniLM index")

    # Local MiniLM fallback has no concept of namespaces — namespaces are only
    # a Pinecone-side partition, not a property of the embeddings themselves.
    return _local_search(question, k)
