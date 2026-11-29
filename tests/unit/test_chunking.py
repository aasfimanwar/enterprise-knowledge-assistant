from __future__ import annotations

import pytest

from eka.documents import Block, ChunkDraft, ParsedDocument
from eka.ingestion.chunking import (
    STRATEGIES,
    ChunkConfig,
    chunk_document,
    embed_text,
    locator_for,
    split_table,
    split_to_fit,
)


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def sentences(n: int, prefix: str) -> str:
    return " ".join(f"{prefix} sentence {i} is here." for i in range(n))


def make_doc() -> ParsedDocument:
    blocks = [
        Block(kind="heading", text="Alpha", level=1, heading_path=("Alpha",)),
        Block(kind="text", text=sentences(40, "alpha"), heading_path=("Alpha",)),
        Block(kind="heading", text="Beta", level=1, heading_path=("Beta",)),
        Block(kind="text", text=sentences(10, "beta"), heading_path=("Beta",)),
        Block(kind="table", text="Item | Limit\nTea | £1\nCoffee | £2", heading_path=("Beta",)),
        Block(kind="text", text=sentences(10, "beta2"), heading_path=("Beta",)),
    ]
    return ParsedDocument(title="Doc", blocks=blocks)


def n_words(text: str) -> int:
    return len(text.split())


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="strategy"):
        ChunkConfig(strategy="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_words"):
        ChunkConfig(max_words=5)
    with pytest.raises(ValueError, match="overlap"):
        ChunkConfig(max_words=100, overlap_words=60)
    with pytest.raises(ValueError, match="parent_max_words"):
        ChunkConfig(max_words=100, parent_max_words=50)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_chunk_exceeds_the_word_budget(strategy: str) -> None:
    cfg = ChunkConfig(strategy=strategy, max_words=60, overlap_words=10, parent_max_words=200)  # type: ignore[arg-type]
    drafts, _ = chunk_document(make_doc(), cfg)
    assert drafts
    assert all(n_words(d.text) <= cfg.max_words for d in drafts)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunking_is_deterministic_and_ordinals_are_sequential(strategy: str) -> None:
    cfg = ChunkConfig(strategy=strategy, max_words=60, overlap_words=10, parent_max_words=200)  # type: ignore[arg-type]
    a, pa = chunk_document(make_doc(), cfg)
    b, pb = chunk_document(make_doc(), cfg)
    assert a == b and pa == pb
    assert [d.ordinal for d in a] == list(range(len(a)))


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_no_content_is_lost(strategy: str) -> None:
    cfg = ChunkConfig(strategy=strategy, max_words=60, overlap_words=10)  # type: ignore[arg-type]
    drafts, _ = chunk_document(make_doc(), cfg)
    seen = {word for d in drafts for word in d.text.split()}
    for block in make_doc().blocks:
        assert set(block.text.split()) <= seen | set("|")


def test_fixed_windows_overlap() -> None:
    doc = ParsedDocument(blocks=[Block(kind="text", text=words(200))])
    drafts, _ = chunk_document(doc, ChunkConfig(strategy="fixed", max_words=60, overlap_words=10))
    for first, second in zip(drafts, drafts[1:], strict=False):
        assert first.text.split()[-10:] == second.text.split()[:10]


def test_structure_chunks_never_cross_headings() -> None:
    cfg = ChunkConfig(strategy="structure", max_words=60, overlap_words=0)
    drafts, _ = chunk_document(make_doc(), cfg)
    for d in drafts:
        assert not ("alpha" in d.text and "beta" in d.text)
        expected = "Alpha" if "alpha" in d.text else "Beta"
        assert d.heading_path == (expected,)
    assert all("Alpha" not in d.text.split() for d in drafts), (
        "headings live in the path, not the text"
    )


def test_recursive_keeps_heading_text_inline() -> None:
    drafts, _ = chunk_document(
        make_doc(), ChunkConfig(strategy="recursive", max_words=60, overlap_words=10)
    )
    assert any("Alpha" in d.text.split() for d in drafts)


def test_small_table_stays_whole_in_its_own_chunk() -> None:
    drafts, _ = chunk_document(
        make_doc(), ChunkConfig(strategy="structure", max_words=60, overlap_words=0)
    )
    tables = [d for d in drafts if d.kind == "table"]
    assert len(tables) == 1
    assert tables[0].text == "Item | Limit\nTea | £1\nCoffee | £2"


def test_large_table_splits_by_rows_and_repeats_the_header() -> None:
    rows = "\n".join(f"Row{i} | value{i} extra words here" for i in range(40))
    pieces = split_table(f"Name | Value\n{rows}", 30)
    assert len(pieces) > 1
    assert all(p.splitlines()[0] == "Name | Value" for p in pieces)
    assert all(n_words(p) <= 30 for p in pieces)


def test_split_to_fit_prefers_sentence_boundaries() -> None:
    text = "One two three. Four five six. Seven eight nine."
    assert split_to_fit(text, 6) == ["One two three. Four five six.", "Seven eight nine."]
    assert all(n_words(p) <= 10 for p in split_to_fit(words(25), 10))


def test_parent_child_links_children_to_parents() -> None:
    cfg = ChunkConfig(strategy="parent_child", max_words=40, overlap_words=0, parent_max_words=120)
    drafts, parents = chunk_document(make_doc(), cfg)
    assert parents
    for d in drafts:
        assert d.parent_key in parents
        assert d.text in parents[d.parent_key]
    assert all(n_words(text) <= cfg.parent_max_words for text in parents.values())
    # a parent never mixes sections
    assert not any("alpha" in t and "beta" in t for t in parents.values())


def test_locators() -> None:
    pdf_blocks = [Block(kind="text", text="a", page=3), Block(kind="text", text="b", page=4)]
    assert locator_for(pdf_blocks[:1], "page") == "page 3"
    assert locator_for(pdf_blocks, "page") == "pages 3-4"
    assert locator_for(pdf_blocks[:1], "slide") == "slide 3"
    heading = Block(kind="text", text="x", heading_path=("A", "B"))
    assert locator_for([heading], None) == "A > B"
    assert locator_for([Block(kind="text", text="x")], None) == "document"


def test_contextual_header_is_optional() -> None:
    draft = ChunkDraft(text="body", locator="x", heading_path=("Sec", "Sub"), ordinal=0)
    assert embed_text(draft, "Title", False) == "body"
    assert embed_text(draft, "Title", True) == "Title | Sec > Sub\nbody"
    bare = ChunkDraft(text="body", locator="x", ordinal=0)
    assert embed_text(bare, "Title", True) == "Title\nbody"


def test_empty_document_yields_no_chunks() -> None:
    for strategy in STRATEGIES:
        drafts, parents = chunk_document(ParsedDocument(blocks=[]), ChunkConfig(strategy=strategy))
        assert drafts == [] and parents == {}
