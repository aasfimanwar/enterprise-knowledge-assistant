"""A US variant that says it covers UK employees was once repeated back as an answer."""

from __future__ import annotations

from pathlib import Path

US_DOCS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic" / "hr" / "us"


def test_us_documents_do_not_claim_to_cover_uk_employees() -> None:
    documents = sorted(US_DOCS.glob("*.md"))
    assert documents
    for document in documents:
        text = document.read_text(encoding="utf-8")
        assert "UK employees" not in text, document.name
        assert "UK-based" not in text, document.name
