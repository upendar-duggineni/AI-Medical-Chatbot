"""Download the FDA Orange Book zip, parse ``products.txt``, load into SQLite.

Idempotent: re-running after a successful load is a no-op unless --force is passed.
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import sys
import zipfile
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402
from app.rag.drugs import orange_book  # noqa: E402

logger = logging.getLogger("ingest.orange_book")

DOWNLOAD_URL = "https://www.fda.gov/media/76860/download?attachment"
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}

PRODUCTS_COLUMNS = [
    "ingredient", "df_route", "trade_name", "applicant", "strength",
    "appl_type", "appl_no", "product_no", "te_code", "approval_date",
    "rld", "rs", "type", "applicant_full",
]


def _download_zip(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, headers=HEADERS, follow_redirects=True) as client:
        logger.info("Downloading Orange Book zip from %s", DOWNLOAD_URL)
        resp = client.get(DOWNLOAD_URL)
        resp.raise_for_status()
    dest.write_bytes(resp.content)
    logger.info("Saved to %s (%.1f MB)", dest, len(resp.content) / 1024 / 1024)
    return dest


def _parse_products(zip_bytes: bytes) -> list[dict]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        target = None
        for name in zf.namelist():
            if name.lower().endswith("products.txt"):
                target = name
                break
        if target is None:
            raise RuntimeError("products.txt not found in Orange Book zip.")
        with zf.open(target) as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text, delimiter="~")
            rows = []
            for raw in reader:
                mapped = {
                    "ingredient": (raw.get("Ingredient") or "").strip(),
                    "df_route": (raw.get("DF;Route") or "").strip(),
                    "trade_name": (raw.get("Trade_Name") or "").strip(),
                    "applicant": (raw.get("Applicant") or "").strip(),
                    "strength": (raw.get("Strength") or "").strip(),
                    "appl_type": (raw.get("Appl_Type") or "").strip(),
                    "appl_no": (raw.get("Appl_No") or "").strip(),
                    "product_no": (raw.get("Product_No") or "").strip(),
                    "te_code": (raw.get("TE_Code") or "").strip(),
                    "approval_date": (raw.get("Approval_Date") or "").strip(),
                    "rld": (raw.get("RLD") or "").strip(),
                    "rs": (raw.get("RS") or "").strip(),
                    "type": (raw.get("Type") or "").strip(),
                    "applicant_full": (raw.get("Applicant_Full_Name") or "").strip(),
                }
                if mapped["ingredient"] and mapped["appl_no"]:
                    rows.append(mapped)
    return rows


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Download + load the FDA Orange Book into SQLite.")
    parser.add_argument("--zip", default=None, help="Local zip path; skips the FDA download.")
    parser.add_argument("--force", action="store_true", help="Reload even if the DB already has rows.")
    parser.add_argument("--dry-run", action="store_true", help="Download + parse but skip the DB write.")
    args = parser.parse_args(argv)

    existing = orange_book.count_products()
    if existing and not args.force and not args.dry_run:
        logger.info("Orange Book already loaded (%d rows). Use --force to reload.", existing)
        return 0

    if args.zip:
        zip_path = Path(args.zip)
        if not zip_path.exists():
            logger.error("Zip not found: %s", zip_path)
            return 2
        zip_bytes = zip_path.read_bytes()
    else:
        cache_dir = Path(get_settings().drug_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / "orange_book.zip"
        try:
            _download_zip(zip_path)
        except Exception as exc:
            logger.error("Download failed: %s", exc)
            return 3
        zip_bytes = zip_path.read_bytes()

    rows = _parse_products(zip_bytes)
    logger.info("Parsed %d product rows from products.txt", len(rows))

    if args.dry_run:
        logger.info("Dry run — skipping DB write.")
        return 0

    orange_book.seed(rows)
    logger.info("Loaded into %s (%d rows total)", orange_book.db_path(), orange_book.count_products())
    return 0


if __name__ == "__main__":
    sys.exit(main())
