"""Upsert the drug-source JSONLs into Pinecone under their namespaces.

Reads:
  data/processed/medlineplus_drugs.jsonl  -> namespace: medlineplus-drugs
  data/processed/dailymed_labels.jsonl    -> namespace: dailymed-labels

Idempotent (deterministic vector IDs based on topic_id). Supports:
  --source medlineplus|dailymed|all   (default: all)
  --limit N                           (default: 0 = everything)
  --dry-run                           (plan only; no embeddings, no upserts)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from hashlib import sha1
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402
from app.services import embeddings as emb  # noqa: E402
from app.services import pinecone_client  # noqa: E402

logger = logging.getLogger("ingest.drug_vectors")

BATCH = 20
PACING = 0.5

SOURCES = {
    "medlineplus": {
        "path": Path("data/processed/medlineplus_drugs.jsonl"),
        "namespace_setting": "pinecone_namespace_medlineplus_drugs",
        "default_namespace": "medlineplus-drugs",
    },
    "dailymed": {
        "path": Path("data/processed/dailymed_labels.jsonl"),
        "namespace_setting": "pinecone_namespace_dailymed_labels",
        "default_namespace": "dailymed-labels",
    },
    "who": {
        "path": Path("data/processed/who_factsheets.jsonl"),
        "namespace_setting": "pinecone_namespace_who_factsheets",
        "default_namespace": "who-factsheets",
    },
}


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping bad JSON line %d in %s: %s", i, path, exc)
    return rows


def _vector_id(entry: dict) -> str:
    topic = entry.get("topic_id") or entry.get("title") or entry.get("seed") or ""
    return f"drug-{sha1(topic.encode('utf-8')).hexdigest()[:20]}"


def _embed_text_for(entry: dict) -> str:
    title = entry.get("title", "")
    aliases = "; ".join(entry.get("also_called") or [])
    text = entry.get("text") or ""
    return f"Title: {title}\nAliases: {aliases}\nContent: {text}"


def _metadata(entry: dict) -> dict:
    return {
        "source": entry.get("source", ""),
        "topic_id": entry.get("topic_id", ""),
        "title": entry.get("title", ""),
        "url": entry.get("url", ""),
        "also_called": (entry.get("also_called") or [])[:8],
        "text": (entry.get("text") or "")[:3500],
        "rxcui": entry.get("rxcui", ""),
        "ingredient": entry.get("ingredient", ""),
    }


def _upsert_source(key: str, rows: list[dict], namespace: str, dry_run: bool) -> int:
    logger.info("Source=%s namespace=%s rows=%d", key, namespace, len(rows))
    if dry_run:
        return 0

    pinecone_client.ensure_index(dimension=emb.embedding_dim())
    index = pinecone_client.get_index()

    total = 0
    t0 = time.time()
    for batch_start in range(0, len(rows), BATCH):
        batch = rows[batch_start : batch_start + BATCH]
        texts = [_embed_text_for(e) for e in batch]
        vectors = emb.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        payload = [
            {
                "id": _vector_id(entry),
                "values": vectors[i].tolist(),
                "metadata": _metadata(entry),
            }
            for i, entry in enumerate(batch)
        ]
        index.upsert(vectors=payload, namespace=namespace)
        total += len(batch)
        logger.info("Upserted %d / %d (%.1fs elapsed)", total, len(rows), time.time() - t0)
        if batch_start + BATCH < len(rows):
            time.sleep(PACING)

    logger.info("Source=%s done: %d vectors in %.1fs", key, total, time.time() - t0)
    return total


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Upsert drug JSONLs to Pinecone.")
    parser.add_argument("--source", choices=["medlineplus", "dailymed", "who", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    if not args.dry_run and not settings.pinecone_api_key:
        logger.error("PINECONE_API_KEY not set.")
        return 2

    sources = ["medlineplus", "dailymed", "who"] if args.source == "all" else [args.source]
    total_upserted = 0
    for key in sources:
        spec = SOURCES[key]
        path = spec["path"]
        if not path.exists():
            logger.warning("Missing %s (run the ingest script first).", path)
            continue
        rows = _read_jsonl(path)
        if args.limit > 0:
            rows = rows[: args.limit]
        namespace = getattr(settings, spec["namespace_setting"]) or spec["default_namespace"]
        total_upserted += _upsert_source(key, rows, namespace, args.dry_run)

    logger.info("All sources done. Upserted %d vectors total.", total_upserted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
