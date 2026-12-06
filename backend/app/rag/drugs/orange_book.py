"""FDA Orange Book: find therapeutic equivalents for a given drug.

The Orange Book is a tab-delimited products.txt file maintained by the FDA.
``scripts/load_orange_book.py`` downloads + parses it into a SQLite file
pointed to by ``ORANGE_BOOK_DB`` (defaults to ``<DRUG_CACHE_DIR>/orange_book.sqlite``).

``find_equivalents(ingredient, strength=None)`` returns rows that share the
therapeutic-equivalence (``te_code``) class. When strength is supplied we
filter further; otherwise we return every approved product for the ingredient.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

from app.core.config import get_settings

logger = logging.getLogger("rag.drugs.orange_book")

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    appl_no        TEXT,
    product_no     TEXT,
    ingredient     TEXT NOT NULL,
    df_route       TEXT,
    trade_name     TEXT,
    applicant      TEXT,
    strength       TEXT,
    te_code        TEXT,
    approval_date  TEXT,
    rld            TEXT,
    type           TEXT,
    applicant_full TEXT,
    PRIMARY KEY (appl_no, product_no)
);
CREATE INDEX IF NOT EXISTS ix_products_ingredient ON products(ingredient);
CREATE INDEX IF NOT EXISTS ix_products_te_code ON products(te_code);
"""


def db_path() -> Path:
    override = os.getenv("ORANGE_BOOK_DB")
    if override:
        return Path(override)
    settings = get_settings()
    return Path(settings.drug_cache_dir) / "orange_book.sqlite"


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _normalize_ingredient(name: str) -> str:
    return (name or "").strip().upper()


def seed(rows: list[dict]) -> None:
    """Insert or replace a batch of product rows. Used by the loader + tests."""
    if not rows:
        return
    conn = connect()
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO products
            (appl_no, product_no, ingredient, df_route, trade_name, applicant,
             strength, te_code, approval_date, rld, type, applicant_full)
            VALUES
            (:appl_no, :product_no, :ingredient, :df_route, :trade_name, :applicant,
             :strength, :te_code, :approval_date, :rld, :type, :applicant_full)
            """,
            [
                {
                    "appl_no": r.get("appl_no", ""),
                    "product_no": r.get("product_no", ""),
                    "ingredient": _normalize_ingredient(r.get("ingredient", "")),
                    "df_route": r.get("df_route"),
                    "trade_name": r.get("trade_name"),
                    "applicant": r.get("applicant"),
                    "strength": r.get("strength"),
                    "te_code": r.get("te_code"),
                    "approval_date": r.get("approval_date"),
                    "rld": r.get("rld"),
                    "type": r.get("type"),
                    "applicant_full": r.get("applicant_full"),
                }
                for r in rows
            ],
        )
        conn.commit()
    finally:
        conn.close()


def find_equivalents(ingredient: str, strength: str | None = None) -> list[dict]:
    """Return products that match the ingredient (and optionally strength)."""
    if not ingredient or not ingredient.strip():
        return []
    key = _normalize_ingredient(ingredient)

    conn = connect()
    try:
        if strength:
            rows = conn.execute(
                """
                SELECT * FROM products
                WHERE ingredient = ? AND strength = ?
                ORDER BY approval_date DESC
                """,
                (key, strength),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM products WHERE ingredient = ? ORDER BY approval_date DESC",
                (key,),
            ).fetchall()
    finally:
        conn.close()

    return [dict(r) for r in rows]


def count_products() -> int:
    """How many rows are loaded — useful for health checks."""
    try:
        conn = connect()
    except sqlite3.OperationalError:
        return 0
    try:
        return int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])
    finally:
        conn.close()
