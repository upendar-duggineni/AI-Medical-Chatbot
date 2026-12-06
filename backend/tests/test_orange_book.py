"""Orange Book SQLite lookup — isolated, no FDA download."""
from __future__ import annotations

import pytest

from app.rag.drugs import orange_book


@pytest.fixture
def ob_db(tmp_path, monkeypatch):
    path = tmp_path / "orange_book.sqlite"
    monkeypatch.setenv("ORANGE_BOOK_DB", str(path))
    yield path


FIXTURE_ROWS = [
    {
        "appl_no": "N012345",
        "product_no": "001",
        "ingredient": "metformin hydrochloride",
        "df_route": "TABLET;ORAL",
        "trade_name": "GLUCOPHAGE",
        "applicant": "BRISTOL",
        "strength": "500MG",
        "te_code": "AB",
        "approval_date": "1995-03-03",
        "rld": "Yes",
        "type": "RX",
        "applicant_full": "Bristol-Myers Squibb",
    },
    {
        "appl_no": "A012346",
        "product_no": "001",
        "ingredient": "metformin hydrochloride",
        "df_route": "TABLET;ORAL",
        "trade_name": "METFORMIN HCL",
        "applicant": "TEVA",
        "strength": "500MG",
        "te_code": "AB",
        "approval_date": "2001-05-10",
        "rld": "No",
        "type": "RX",
        "applicant_full": "Teva Pharmaceuticals",
    },
    {
        "appl_no": "A012347",
        "product_no": "001",
        "ingredient": "metformin hydrochloride",
        "df_route": "TABLET;ORAL",
        "trade_name": "METFORMIN HCL",
        "applicant": "SUN",
        "strength": "1000MG",
        "te_code": "AB",
        "approval_date": "2004-02-15",
        "rld": "No",
        "type": "RX",
        "applicant_full": "Sun Pharma",
    },
    {
        "appl_no": "N020123",
        "product_no": "001",
        "ingredient": "atorvastatin calcium",
        "df_route": "TABLET;ORAL",
        "trade_name": "LIPITOR",
        "applicant": "PARKE DAVIS",
        "strength": "10MG",
        "te_code": "AB",
        "approval_date": "1996-12-17",
        "rld": "Yes",
        "type": "RX",
        "applicant_full": "Parke-Davis",
    },
    {
        "appl_no": "A020124",
        "product_no": "001",
        "ingredient": "atorvastatin calcium",
        "df_route": "TABLET;ORAL",
        "trade_name": "ATORVASTATIN CALCIUM",
        "applicant": "DR REDDYS",
        "strength": "20MG",
        "te_code": "AB",
        "approval_date": "2012-07-01",
        "rld": "No",
        "type": "RX",
        "applicant_full": "Dr Reddy's",
    },
]


def test_seed_then_find_by_ingredient(ob_db):
    orange_book.seed(FIXTURE_ROWS)
    rows = orange_book.find_equivalents("metformin hydrochloride")
    assert len(rows) == 3
    assert {r["applicant"] for r in rows} == {"BRISTOL", "TEVA", "SUN"}


def test_case_insensitive_ingredient(ob_db):
    orange_book.seed(FIXTURE_ROWS)
    rows = orange_book.find_equivalents("Metformin Hydrochloride")
    assert len(rows) == 3


def test_filter_by_strength(ob_db):
    orange_book.seed(FIXTURE_ROWS)
    rows = orange_book.find_equivalents("metformin hydrochloride", strength="500MG")
    strengths = {r["strength"] for r in rows}
    assert strengths == {"500MG"}
    assert len(rows) == 2


def test_unknown_ingredient_returns_empty(ob_db):
    orange_book.seed(FIXTURE_ROWS)
    assert orange_book.find_equivalents("not-a-drug") == []


def test_empty_ingredient_short_circuits(ob_db):
    orange_book.seed(FIXTURE_ROWS)
    assert orange_book.find_equivalents("") == []
    assert orange_book.find_equivalents("   ") == []


def test_count_products(ob_db):
    assert orange_book.count_products() == 0
    orange_book.seed(FIXTURE_ROWS)
    assert orange_book.count_products() == 5
