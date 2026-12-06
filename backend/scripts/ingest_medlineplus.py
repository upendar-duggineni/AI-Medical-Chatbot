"""Chunk MedlinePlus, embed with Gemini, upsert to Pinecone.

Run from the backend/ directory:

    python -m scripts.ingest_medlineplus              # full ingest, 100 vectors per batch
    python -m scripts.ingest_medlineplus --dry-run    # just prints what would happen
    python -m scripts.ingest_medlineplus --limit 50   # only the first 50 chunks (useful smoke test)

Requires GEMINI_API_KEY and PINECONE_API_KEY in backend/.env.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from hashlib import sha1

from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402
from app.rag.corpus import build_chunks, load_topics  # noqa: E402
from app.services import embeddings as emb  # noqa: E402
from app.services import pinecone_client  # noqa: E402

logger = logging.getLogger("ingest")

BATCH = 20                 # match free-tier Gemini embed RPM budget
PACING_SECONDS = 1.0       # small pause between batches to stay under 100 RPM
MAX_TEXT_METADATA = 3500   # Pinecone per-vector metadata limit is 40KB; keep text comfortably under.


def _chunk_id(chunk: dict, index: int) -> str:
    topic_id = str(chunk.get("topic_id") or chunk.get("title") or "")
    digest = sha1(f"{topic_id}::{index}::{chunk.get('text', '')[:120]}".encode("utf-8")).hexdigest()[:20]
    return f"ml-{digest}"


def _embed_text(chunk: dict) -> str:
    """Text we embed. Mirrors the local MiniLM path."""
    aliases = "; ".join(chunk.get("also_called", []) or [])
    return f"Title: {chunk['title']}\nAliases: {aliases}\nContent: {chunk['text']}"


def _metadata(chunk: dict) -> dict:
    aliases = list(chunk.get("also_called") or [])[:8]
    return {
        "topic_id": str(chunk.get("topic_id") or chunk["title"]),
        "title": chunk["title"],
        "url": chunk.get("url", ""),
        "also_called": aliases,
        "text": chunk["text"][:MAX_TEXT_METADATA],
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Ingest MedlinePlus into Pinecone.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan; skip embeddings and upsert.")
    parser.add_argument("--start", type=int, default=0, help="Skip the first N chunks (resume after a quota pause).")
    parser.add_argument("--limit", type=int, default=0, help="Max chunks to process AFTER --start (0 = all remaining).")
    parser.add_argument("--namespace", default="", help="Pinecone namespace (default: empty / default namespace).")
    args = parser.parse_args(argv)

    settings = get_settings()
    logger.info("Embedding provider: %s (dim=%d)", emb.active_provider(), emb.embedding_dim())

    if not args.dry_run:
        if not settings.pinecone_api_key:
            logger.error("PINECONE_API_KEY is not set. Put it in backend/.env.")
            return 2
        if emb.active_provider() != "gemini":
            logger.warning("GEMINI_API_KEY is not set; ingest will use MiniLM (384-dim).")
            logger.warning("Make sure EMBEDDING_DIM matches your provider before running.")

    topics = load_topics()
    chunks = build_chunks(topics)

    start_offset = max(0, args.start)
    if start_offset >= len(chunks):
        logger.error("--start %d is past the end of the corpus (%d chunks).", start_offset, len(chunks))
        return 1
    remaining = chunks[start_offset:]
    if args.limit > 0:
        remaining = remaining[: args.limit]
    end_offset = start_offset + len(remaining)

    logger.info(
        "Loaded %d topics -> %d chunks; processing %d..%d (%d chunks)",
        len(topics), len(chunks), start_offset, end_offset, len(remaining),
    )
    if not remaining:
        logger.error("No chunks to ingest.")
        return 1

    if args.dry_run:
        sample = remaining[0]
        logger.info("First id in range: %s", _chunk_id(sample, start_offset))
        logger.info("Sample metadata keys: %s", list(_metadata(sample).keys()))
        logger.info("Would embed + upsert %d chunks in batches of %d.", len(remaining), BATCH)
        return 0

    pinecone_client.ensure_index(dimension=emb.embedding_dim())
    index = pinecone_client.get_index()

    total = 0
    t0 = time.time()
    for batch_start in range(0, len(remaining), BATCH):
        batch = remaining[batch_start : batch_start + BATCH]
        original_start = start_offset + batch_start
        texts = [_embed_text(c) for c in batch]
        vectors = emb.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        payload = [
            {
                "id": _chunk_id(chunk, original_start + i),
                "values": vectors[i].tolist(),
                "metadata": _metadata(chunk),
            }
            for i, chunk in enumerate(batch)
        ]
        kwargs = {"vectors": payload}
        if args.namespace:
            kwargs["namespace"] = args.namespace
        index.upsert(**kwargs)
        total += len(batch)
        absolute_done = original_start + len(batch)
        logger.info(
            "Upserted %d / %d (abs %d / %d, %.1fs elapsed)",
            total, len(remaining), absolute_done, len(chunks), time.time() - t0,
        )
        if batch_start + BATCH < len(remaining) and PACING_SECONDS > 0:
            time.sleep(PACING_SECONDS)

    logger.info("Ingest done: %d vectors in %.1fs", total, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
