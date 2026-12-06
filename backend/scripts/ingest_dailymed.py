"""Ingest the top-N DailyMed drug labels into a JSONL file.

DailyMed v2 REST API: https://dailymed.nlm.nih.gov/dailymed/services/v2/
Flow:
1. Read drug names from ``data/top_drugs.txt`` (top N).
2. For each name, hit ``/spls.json?drug_name=<name>`` → SPL set id.
3. Fetch ``/spls/<setid>.json`` → structured label (indications, warnings, etc.).
4. Save one JSON line per label in ``data/processed/dailymed_labels.jsonl``.
5. Resumable via ``DRUG_CACHE_DIR/dailymed_ingest.state.json``.

Pinecone upserts happen downstream once Gemini embedding quota resets. This
script's job is JSONL production. Use ``--dry-run`` to verify the plan.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402

logger = logging.getLogger("ingest.dailymed")

HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}
INTERESTING_SECTIONS = {
    # LOINC codes for the DailyMed structured-product-label sections we keep
    "34067-9": "indications_and_usage",
    "34070-3": "dosage_and_administration",
    "34071-1": "dosage_forms_and_strengths",
    "34068-7": "contraindications",
    "43685-7": "warnings_and_precautions",
    "34084-4": "adverse_reactions",
    "34073-7": "drug_interactions",
    "42232-9": "pregnancy",
    "34081-0": "nursing_mothers",
    "34080-2": "pediatric_use",
    "34083-6": "geriatric_use",
    "34088-5": "overdosage",
    "34089-3": "patient_counseling",
}


def _base_url() -> str:
    return get_settings().dailymed_base_url.rstrip("/")


def _load_seeds(path: Path) -> list[str]:
    names: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            names.append(line)
    # Preserve order, de-duplicate case-insensitively.
    seen: set[str] = set()
    out: list[str] = []
    for n in names:
        low = n.lower()
        if low not in seen:
            seen.add(low)
            out.append(n)
    return out


def _state_path() -> Path:
    root = Path(get_settings().drug_cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root / "dailymed_ingest.state.json"


def _load_state() -> dict:
    p = _state_path()
    if not p.exists():
        return {"finished": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"finished": []}


def _save_state(state: dict) -> None:
    _state_path().write_text(json.dumps(state), encoding="utf-8")


def _search_setid(client: httpx.Client, drug_name: str) -> str | None:
    r = client.get(f"{_base_url()}/spls.json", params={"drug_name": drug_name, "pagesize": 1})
    if not r.is_success:
        return None
    data = r.json() or {}
    rows = data.get("data") or []
    if not rows:
        return None
    return rows[0].get("setid") or rows[0].get("set_id")


HL7_NS = "urn:hl7-org:v3"


def _fetch_label_xml(client: httpx.Client, setid: str) -> ET.Element:
    """DailyMed only serves individual labels as HL7 SPL XML."""
    r = client.get(f"{_base_url()}/spls/{setid}.xml")
    r.raise_for_status()
    # Strip XML processing instructions that ET sometimes trips on.
    return ET.fromstring(r.content)


def _section_text(section: ET.Element) -> str:
    """Flatten the <text> child of a section into readable plain text."""
    text_node = section.find(f"{{{HL7_NS}}}text")
    if text_node is None:
        return ""
    chunks: list[str] = []
    for text in text_node.itertext():
        if text and text.strip():
            chunks.append(text.strip())
    return re.sub(r"\s+", " ", " ".join(chunks)).strip()


def _collect_sections_xml(root: ET.Element) -> dict[str, str]:
    """Walk SPL XML and extract the LOINC-coded sections we care about."""
    sections: dict[str, str] = {}
    for section in root.iter(f"{{{HL7_NS}}}section"):
        code_el = section.find(f"{{{HL7_NS}}}code")
        if code_el is None:
            continue
        loinc = code_el.get("code") or ""
        if loinc not in INTERESTING_SECTIONS:
            continue
        key = INTERESTING_SECTIONS[loinc]
        if key in sections:
            continue  # Keep the first occurrence (usually the top-level section)
        body = _section_text(section)
        if body:
            sections[key] = body[:3500]
    return sections


def _build_text(sections: dict[str, str]) -> str:
    chunks: list[str] = []
    order = [
        "indications_and_usage",
        "contraindications",
        "warnings_and_precautions",
        "adverse_reactions",
        "drug_interactions",
        "pregnancy",
        "nursing_mothers",
        "pediatric_use",
        "geriatric_use",
        "overdosage",
        "patient_counseling",
    ]
    for key in order:
        v = sections.get(key)
        if v:
            heading = key.replace("_", " ").title()
            chunks.append(f"{heading}: {v}")
    return "\n\n".join(chunks)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Ingest DailyMed labels.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed-file", default="data/top_drugs.txt")
    parser.add_argument("--out", default="data/processed/dailymed_labels.jsonl")
    args = parser.parse_args(argv)

    settings = get_settings()
    seed_path = Path(args.seed_file)
    if not seed_path.exists():
        logger.error("Seed file not found: %s", seed_path)
        return 2

    names = _load_seeds(seed_path)
    top_n = args.limit if args.limit > 0 else settings.dailymed_top_n
    names = names[:top_n]

    state = _load_state()
    finished = set(state.get("finished", []))
    todo = [n for n in names if n.lower() not in finished]
    logger.info("Top-N: %d | already done: %d | to process: %d", len(names), len(finished), len(todo))

    if args.dry_run:
        logger.info("Would fetch %d DailyMed labels. Output -> %s", len(todo), args.out)
        for n in todo[:10]:
            logger.info("  - %s", n)
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    t0 = time.time()

    with httpx.Client(timeout=20.0, headers=HEADERS) as client, out_path.open("a", encoding="utf-8") as out_f:
        for name in todo:
            try:
                setid = _search_setid(client, name)
            except Exception as exc:
                logger.warning("DailyMed search failed for %r: %s", name, exc)
                continue
            if not setid:
                logger.info("No DailyMed label for %r", name)
                finished.add(name.lower())
                continue
            try:
                root = _fetch_label_xml(client, setid)
            except Exception as exc:
                logger.warning("DailyMed fetch failed for %r (%s): %s", name, setid, exc)
                continue

            sections = _collect_sections_xml(root)
            text = _build_text(sections)
            if not text:
                logger.info("No usable sections for %r", name)
                finished.add(name.lower())
                continue

            entry = {
                "source": "dailymed-labels",
                "topic_id": f"spl:{setid}",
                "title": f"{name.title()} (FDA label)",
                "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={setid}",
                "also_called": [name],
                "text": text,
                "setid": setid,
                "seed": name,
                "sections": sections,
            }
            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            written += 1
            finished.add(name.lower())

            if written % 10 == 0:
                _save_state({"finished": sorted(finished)})
                logger.info("Written %d labels (%.1fs elapsed)", written, time.time() - t0)

    _save_state({"finished": sorted(finished)})
    logger.info("Done: %d new labels in %.1fs -> %s", written, time.time() - t0, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
