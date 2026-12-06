"""Scrape WHO fact sheets into ``who_factsheets.jsonl``.

- Index: https://www.who.int/news-room/fact-sheets
- Detail pages: /news-room/fact-sheets/detail/<slug>

Each fact sheet becomes one JSONL entry with the same shape as our other
sources, so the existing Pinecone upsert pipeline accepts it unchanged.

Resumable via ``DRUG_CACHE_DIR/who_ingest.state.json``. Supports ``--dry-run``
and ``--limit``.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

from app.core.config import get_settings  # noqa: E402

logger = logging.getLogger("ingest.who")

INDEX_URL = "https://www.who.int/news-room/fact-sheets"
BASE = "https://www.who.int"
HEADERS = {"User-Agent": "AI-Medical-Chatbot/1.0 (educational project)"}
POLITE_DELAY = 0.5  # seconds between detail fetches


def _state_path() -> Path:
    root = Path(get_settings().drug_cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root / "who_ingest.state.json"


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


def _list_detail_links(client: httpx.Client) -> list[str]:
    r = client.get(INDEX_URL)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    seen: set[str] = set()
    out: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/fact-sheets/detail/" not in href:
            continue
        if href.startswith("/"):
            href = BASE + href
        if href in seen:
            continue
        seen.add(href)
        out.append(href)
    return out


def _slug(url: str) -> str:
    return url.rstrip("/").split("/")[-1]


def _parse_detail(html: str, url: str) -> dict | None:
    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.find("h1")
    title = title_el.get_text(strip=True) if title_el else ""
    body = soup.find("div", class_="sf-detail-body-wrapper") or soup.find("article") or soup.find("main")
    if not title or not body:
        return None
    text = body.get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 200:
        return None
    return {
        "source": "who-factsheets",
        "topic_id": f"who:{_slug(url)}",
        "title": title,
        "url": url,
        "also_called": [title],
        "text": text[:3500],
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")

    parser = argparse.ArgumentParser(description="Scrape WHO fact sheets.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="data/processed/who_factsheets.jsonl")
    args = parser.parse_args(argv)

    with httpx.Client(timeout=30.0, headers=HEADERS, follow_redirects=True) as client:
        try:
            links = _list_detail_links(client)
        except Exception as exc:
            logger.error("Could not fetch WHO fact-sheets index: %s", exc)
            return 2

        logger.info("Found %d fact-sheet links in the index.", len(links))
        if args.limit > 0:
            links = links[: args.limit]

        state = _load_state()
        finished = set(state.get("finished", []))
        todo = [u for u in links if u not in finished]
        logger.info("Already done: %d | to process: %d", len(finished), len(todo))

        if args.dry_run:
            logger.info("Would fetch %d pages. Output -> %s", len(todo), args.out)
            for u in todo[:5]:
                logger.info("  - %s", u)
            return 0

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        written = 0
        t0 = time.time()
        with out_path.open("a", encoding="utf-8") as out_f:
            for url in todo:
                try:
                    r = client.get(url)
                    r.raise_for_status()
                except Exception as exc:
                    logger.warning("Fetch failed for %s: %s", url, str(exc)[:200])
                    continue

                entry = _parse_detail(r.text, url)
                if entry is None:
                    logger.info("Skipping (empty parse): %s", url)
                    finished.add(url)
                    continue

                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                out_f.flush()
                written += 1
                finished.add(url)

                if written % 20 == 0:
                    _save_state({"finished": sorted(finished)})
                    logger.info("Written %d entries (%.1fs elapsed)", written, time.time() - t0)

                time.sleep(POLITE_DELAY)

        _save_state({"finished": sorted(finished)})
        logger.info("Done: %d entries in %.1fs -> %s", written, time.time() - t0, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
