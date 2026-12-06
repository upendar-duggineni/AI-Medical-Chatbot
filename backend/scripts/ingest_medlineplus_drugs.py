"""Build ``medlineplus_drugs.jsonl`` by fetching MedlinePlus Connect drug pages.

Workflow (idempotent, resumable):
1. Read drug names from ``data/top_drugs.txt``.
2. Resolve each via RxNorm (cached on disk).
3. Fetch its MedlinePlus Connect entry (English, patient-education JSON).
4. Save one JSON line per entry to ``data/processed/medlineplus_drugs.jsonl``.
5. A checkpoint file in ``DRUG_CACHE_DIR/medlineplus_ingest.state.json`` lets
   the script resume after interruption without re-downloading finished entries.

Pinecone upserts are the responsibility of the follow-on ``ingest_dailymed.py`` /
semantic layer; this script's job is to produce the clean JSONL. Use
``--dry-run`` to print the plan without network.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402
from app.rag.drugs import rxnorm  # noqa: E402

logger = logging.getLogger("ingest.medlineplus_drugs")

CONNECT_URL = "https://connect.medlineplus.gov/service"
RXCUI_CODE_SYSTEM = "2.16.840.1.113883.6.88"
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}


def _load_seeds(path: Path) -> list[str]:
    names: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        names.append(line)
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        low = n.lower()
        if low not in seen:
            seen.add(low)
            out.append(n)
    return out


def _state_path() -> Path:
    settings = get_settings()
    root = Path(settings.drug_cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root / "medlineplus_ingest.state.json"


def _load_state() -> dict:
    path = _state_path()
    if not path.exists():
        return {"finished": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"finished": []}


def _save_state(state: dict) -> None:
    _state_path().write_text(json.dumps(state), encoding="utf-8")


def _fetch_connect(client: httpx.Client, rxcui: str) -> dict:
    r = client.get(
        CONNECT_URL,
        params={
            "mainSearchCriteria.v.cs": RXCUI_CODE_SYSTEM,
            "mainSearchCriteria.v.c": rxcui,
            "informationRecipient.languageCode.c": "en",
            "knowledgeResponseType": "application/json",
        },
    )
    r.raise_for_status()
    return r.json() or {}


def _parse_entry(connect_json: dict, seed_name: str, rxnorm_result) -> dict | None:
    feed = connect_json.get("feed") or {}
    entries = feed.get("entry") or []
    if not entries:
        return None
    entry = entries[0]
    title = ((entry.get("title") or {}).get("_value") or "").strip()
    summary_html = ((entry.get("summary") or {}).get("_value") or "")
    link = entry.get("link") or []
    url = (link[0] or {}).get("href") if link else ""
    if not title or not summary_html:
        return None
    return {
        "source": "medlineplus-drugs",
        "topic_id": f"rxcui:{rxnorm_result.rxcui}",
        "title": title,
        "url": url,
        "also_called": list(dict.fromkeys(
            [rxnorm_result.ingredient or seed_name]
            + (rxnorm_result.brand_names or [])
            + (rxnorm_result.synonyms or [])
        ))[:12],
        "text": summary_html,
        "rxcui": rxnorm_result.rxcui,
        "ingredient": rxnorm_result.ingredient,
        "seed": seed_name,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Ingest MedlinePlus drug entries.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; skip network.")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N seeds.")
    parser.add_argument(
        "--seed-file",
        default="data/top_drugs.txt",
        help="One drug name per line (default: data/top_drugs.txt).",
    )
    parser.add_argument(
        "--out",
        default="data/processed/medlineplus_drugs.jsonl",
        help="Output JSONL path.",
    )
    args = parser.parse_args(argv)

    seed_path = Path(args.seed_file)
    if not seed_path.exists():
        logger.error("Seed file not found: %s", seed_path)
        return 2

    names = _load_seeds(seed_path)
    if args.limit > 0:
        names = names[: args.limit]

    state = _load_state()
    finished = set(state.get("finished", []))
    todo = [n for n in names if n.lower() not in finished]
    logger.info("Seeds: %d | already done: %d | to process: %d", len(names), len(finished), len(todo))

    if args.dry_run:
        logger.info("Would fetch %d entries. Output -> %s", len(todo), args.out)
        for name in todo[:10]:
            logger.info("  - %s", name)
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    t0 = time.time()

    with httpx.Client(timeout=15.0, headers=HEADERS) as client, out_path.open("a", encoding="utf-8") as out_f:
        for name in todo:
            try:
                rxn = rxnorm.normalize(name, client=client)
            except Exception as exc:
                logger.warning("RxNorm failed for %r: %s", name, exc)
                continue
            if not rxn.rxcui:
                logger.info("Skipping %r: no RxCUI", name)
                finished.add(name.lower())
                continue
            try:
                payload = _fetch_connect(client, rxn.rxcui)
            except Exception as exc:
                logger.warning("MedlinePlus Connect failed for %r: %s", name, exc)
                continue

            entry = _parse_entry(payload, name, rxn)
            if entry is None:
                logger.info("No MedlinePlus patient entry for %r (rxcui=%s)", name, rxn.rxcui)
                finished.add(name.lower())
                continue

            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            written += 1
            finished.add(name.lower())

            if written % 10 == 0:
                _save_state({"finished": sorted(finished)})
                logger.info("Written %d entries (%.1fs elapsed)", written, time.time() - t0)

    _save_state({"finished": sorted(finished)})
    logger.info("Done: %d new entries in %.1fs -> %s", written, time.time() - t0, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
