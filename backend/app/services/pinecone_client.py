"""Lazy Pinecone client + index bootstrap.

Pinecone access is optional. The app runs fine without a key: semantic search
falls back to the local MiniLM index. When a key *is* set, calling `get_index()`
ensures the serverless index exists with the expected dimension.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from app.core.config import get_settings

logger = logging.getLogger("services.pinecone")


def is_enabled() -> bool:
    return get_settings().pinecone_enabled


@lru_cache(maxsize=1)
def get_client():
    """Return a cached Pinecone client. Raises if no API key is configured."""
    from pinecone import Pinecone  # imported lazily

    settings = get_settings()
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not set.")
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(dimension: int | None = None):
    """Create the configured index if it does not exist."""
    from pinecone import ServerlessSpec

    settings = get_settings()
    client = get_client()
    name = settings.pinecone_index
    dim = dimension or settings.embedding_dim

    existing = {idx["name"] for idx in client.list_indexes()}
    if name in existing:
        return

    logger.info("Creating Pinecone index %s (dim=%d) in %s/%s", name, dim, settings.pinecone_cloud, settings.pinecone_region)
    client.create_index(
        name=name,
        dimension=dim,
        metric="cosine",
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


@lru_cache(maxsize=1)
def get_index():
    """Return the Pinecone index handle, creating it if needed."""
    ensure_index()
    settings = get_settings()
    return get_client().Index(settings.pinecone_index)
