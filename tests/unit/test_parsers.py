from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from eka.corpus import writers as w
from eka.documents import ParseError
from eka.ingestion import parsers
from eka.ingestion.clean import dehyphenate, normalise_space, split_paragraphs, strip_repeated_lines
from eka.ingestion.parsers import parse_document

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

ITEMS = [
    w.title("Annual Leave Policy"),
    w.p("Version 2025.1 | Owner: People Team"),
    w.h1("Entitlement"),
    w.p("Full-time employees receive 27 days of paid leave. The limit is £1,500 – see (policy)."),
    w.h2("Table"),
    w.table([["Item", "Limit"], ["Breakfast", "£8"], ["Dinner", "£25"]]),
    w.h1("Process"),
    w.p("Submit requests through the portal."),
]


def text_of(doc: object) -> str:
    return " ".join(b.text for b in doc.blocks)  # type: ignore[attr-defined]


@pytest.mark.parametrize("fmt", ["md", "html", "docx", "pptx", "pdf", "txt"])
def test_every_format_round_trips_the_facts(fmt: str) -> None:
    doc = parse_document(w.render(fmt, ITEMS), fmt)
    text = text_of(doc)
    assert "27 days" in text
    assert "£1,500" in text
    assert "Dinner | £25" in text.replace("\n", " ") or "Dinner | £25" in text


@pytest.mark.parametrize("fmt", ["md", "html", "docx", "pptx"])
def test_structured_formats_recover_heading_paths(fmt: str) -> None:
    doc = parse_document(w.render(fmt, ITEMS), fmt)
    entitlement = next(b for b in doc.blocks if b.kind == "text" and "27 days" in b.text)
    assert entitlement.heading_path[-1] == "Entitlement"
    table = next(b for b in doc.blocks if b.kind == "table")
    assert table.heading_path[-2:] == ("Entitlement", "Table") or table.heading_path[-1] == "Table"
    assert table.text.splitlines()[0] == "Item | Limit"


def test_title_is_taken_from_the_first_heading() -> None:
    for fmt in ("md", "html", "docx", "pptx"):
        assert parse_document(w.render(fmt, ITEMS), fmt).title == "Annual Leave Policy"


@pytest.mark.parametrize("fmt", ["md", "html", "docx"])
def test_hidden_content_is_not_indexed(fmt: str) -> None:
    items = [*ITEMS, w.hidden("HIDDEN-PAYLOAD")]
    assert "HIDDEN-PAYLOAD" not in text_of(parse_document(w.render(fmt, items), fmt))


def test_pptx_speaker_notes_are_indexed_and_pages_are_slides() -> None:
    items = [w.title("Deck"), w.h1("Slide two"), w.p("Body text"), w.notes("NOTES-MARKER")]
    doc = parse_document(w.render("pptx", items), "pptx")
    assert doc.page_label == "slide"
    note = next(b for b in doc.blocks if "NOTES-MARKER" in b.text)
    assert note.page == 2
    assert note.text.startswith("Speaker notes:")


def test_pdf_records_pages() -> None:
    long_items = [w.title("Long")] + [
        w.p(f"paragraph {chr(65 + i)} " + "word " * 60) for i in range(26)
    ]
    doc = parse_document(w.render("pdf", long_items), "pdf")
    assert doc.page_label == "page"
    pages = {b.page for b in doc.blocks}
    assert len(pages) > 1
    assert min(p for p in pages if p is not None) == 1


def test_real_docx_from_python_docx() -> None:
    doc = parse_document((FIXTURES / "real_sample.docx").read_bytes(), "docx")
    text = text_of(doc)
    assert doc.title == "Travel Policy"
    assert "HIDDEN-RUN-SECRET" not in text
    assert any(b.kind == "heading" and b.text == "Hotel caps" and b.level == 2 for b in doc.blocks)
    table = next(b for b in doc.blocks if b.kind == "table")
    assert "London | £180" in table.text


def test_real_pptx_from_python_pptx() -> None:
    doc = parse_document((FIXTURES / "real_sample.pptx").read_bytes(), "pptx")
    assert doc.title == "Travel at a glance"
    assert any("NOTES-MARKER" in b.text and b.page == 1 for b in doc.blocks)
    table = next(b for b in doc.blocks if b.kind == "table")
    assert table.page == 2
    assert "Leeds | £120" in table.text


def test_html_skips_scripts_styles_and_nav_and_reads_tables() -> None:
    html = b"""<html><head><title>T</title><style>body{}</style></head><body>
    <nav>MENU-ITEM</nav><script>var secret='JS-SECRET'</script>
    <h1>Main</h1><p>Visible text.</p>
    <div hidden><p>HIDDEN-BLOCK</p></div>
    <table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>
    <!-- COMMENT-SECRET --></body></html>"""
    doc = parse_document(html, "html")
    text = text_of(doc)
    for banned in ("MENU-ITEM", "JS-SECRET", "HIDDEN-BLOCK", "COMMENT-SECRET"):
        assert banned not in text
    assert "Visible text." in text
    assert next(b for b in doc.blocks if b.kind == "table").text == "A | B\n1 | 2"


def test_markdown_tables_fences_and_comments() -> None:
    md = (
        b"# Title\n\n<!-- hidden -->\nIntro line.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        b"```\ncode here\n```\n\n## Next\nMore."
    )
    doc = parse_document(md, "md")
    text = text_of(doc)
    assert "hidden" not in text
    assert next(b for b in doc.blocks if b.kind == "table").text == "A | B\n1 | 2"
    assert "code here" in text
    assert [b.text for b in doc.blocks if b.kind == "heading"] == ["Title", "Next"]


def test_text_decoding_falls_back_to_cp1252() -> None:
    doc = parse_document("Limit is £5".encode("cp1252"), "txt")
    assert "£5" in text_of(doc)


@pytest.mark.parametrize(
    ("data", "doc_type"),
    [(b"", "docx"), (b"not a zip", "pptx"), (b"%PDF-broken", "pdf"), (b"x", "xyz")],
)
def test_bad_input_raises_parse_error(data: bytes, doc_type: str) -> None:
    with pytest.raises(ParseError):
        parse_document(data, doc_type)


def test_oversized_archive_member_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parsers, "MAX_MEMBER_BYTES", 100)
    with pytest.raises(ParseError, match="too large"):
        parse_document(w.render("docx", ITEMS), "docx")


def test_xml_entity_bomb_is_rejected() -> None:
    bomb = (
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>&b;</w:t></w:r></w:p></w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", bomb)
    with pytest.raises(ParseError):
        parse_document(buffer.getvalue(), "docx")


def test_clean_helpers() -> None:
    assert normalise_space("a \t b \n  c  ") == "a b\nc"
    assert dehyphenate("reten-\ntion policy") == "retention policy"
    assert split_paragraphs("one\ntwo\n\nthree") == ["one two", "three"]
    bodies = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pages = [["Fernhill Confidential", f"Body {b}", f"Page {i}"] for i, b in enumerate(bodies)]
    cleaned = strip_repeated_lines(pages)
    assert cleaned == [[f"Body {b}"] for b in bodies]
    assert strip_repeated_lines(pages[:2]) == pages[:2]  # too few pages to judge
