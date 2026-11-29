from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from eka.corpus import writers as w
from eka.embedding.hashing import HashingEmbedder
from eka.ingestion.chunking import ChunkConfig
from eka.ingestion.pipeline import hamming, simhash
from eka.principals import acl_allows
from eka.retrieval.baseline import DenseRetriever, RetrievalResult
from eka.vectorstore.base import EmbedderMismatchError, Hit, QueryFilter
from tests.helpers import Doc, Stack, text_doc, write_corpus

ALL = frozenset({"*", "group:all-staff"})
HR = frozenset({"*", "group:all-staff", "group:hr"})


def retrieve(
    stack: Stack,
    query: str,
    principals: frozenset[str] = ALL,
    top_k: int = 5,
    current_only: bool = True,
) -> RetrievalResult:
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    return retriever.retrieve(query, principals, top_k=top_k, current_only=current_only)


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[Stack]:
    s = Stack(tmp_path / "corpus")
    yield s
    s.close()


def test_first_run_adds_and_second_run_changes_nothing(stack: Stack) -> None:
    write_corpus(
        stack.root,
        [
            text_doc("a.md", "Annual leave is 27 days."),
            text_doc("b.txt", "VPN sessions last 8 hours."),
        ],
    )
    first = stack.run()
    assert (first.seen, first.added, first.unchanged, first.failed) == (2, 2, 0, 0)
    chunks = stack.store.count()
    second = stack.run()
    assert (second.added, second.updated, second.unchanged) == (0, 0, 2)
    assert second.chunks_upserted == 0
    assert stack.store.count() == chunks


def test_changed_content_replaces_stale_chunks(stack: Stack) -> None:
    write_corpus(
        stack.root, [text_doc("a.md", "Annual leave is 27 days. " + "filler sentence here. " * 80)]
    )
    stack.run()
    old_ids = set(stack.state.chunk_ids(stack.state.active_doc_ids().pop()))
    write_corpus(stack.root, [text_doc("a.md", "Annual leave is 30 days.")])
    report = stack.run()
    assert report.updated == 1
    new_ids = set(stack.state.chunk_ids(stack.state.active_doc_ids().pop()))
    assert new_ids.isdisjoint(old_ids)
    assert stack.store.count() == len(new_ids)
    assert "30 days" in retrieve(stack, "annual leave days").chunks[0].text


def test_acl_only_change_rewrites_access(stack: Stack) -> None:
    write_corpus(
        stack.root, [text_doc("a.md", "Salary bands are confidential.", acl=["group:all-staff"])]
    )
    stack.run()
    assert retrieve(stack, "salary bands").chunks
    write_corpus(stack.root, [text_doc("a.md", "Salary bands are confidential.", acl=["group:hr"])])
    report = stack.run()
    assert report.updated == 1
    assert retrieve(stack, "salary bands", ALL).chunks == []
    assert retrieve(stack, "salary bands", HR).chunks


def test_document_removed_from_source_is_tombstoned(stack: Stack) -> None:
    write_corpus(stack.root, [text_doc("a.md", "Alpha text."), text_doc("b.md", "Beta text.")])
    stack.run()
    write_corpus(stack.root, [text_doc("a.md", "Alpha text.")])
    report = stack.run()
    assert report.deleted == 1 and report.chunks_deleted >= 1
    assert stack.state.counts()["documents_deleted"] == 1
    assert all(c.uri == "a.md" for c in retrieve(stack, "text", top_k=10).chunks)
    # coming back re-adds it
    write_corpus(stack.root, [text_doc("a.md", "Alpha text."), text_doc("b.md", "Beta text.")])
    assert stack.run().added == 1


def test_unparseable_document_goes_to_dead_letter_queue_and_old_chunks_survive(
    stack: Stack,
) -> None:
    write_corpus(
        stack.root,
        [
            text_doc("good.md", "Good doc stays."),
            Doc("b.docx", [w.title("B"), w.p("Beta docx text.")]),
        ],
    )
    stack.run()
    write_corpus(
        stack.root, [text_doc("good.md", "Good doc stays."), Doc("b.docx", [], raw=b"corrupt")]
    )
    report = stack.run()
    assert report.failed == 1 and report.failures[0][:2] == ("b.docx", "parse")
    assert [r["uri"] for r in stack.state.failures()] == ["b.docx"]
    assert any("Beta docx" in c.text for c in retrieve(stack, "beta docx text").chunks)
    stack.run()  # same failure again increments attempts, does not duplicate
    assert stack.state.failures()[0]["attempts"] == 2
    write_corpus(
        stack.root,
        [text_doc("good.md", "Good doc stays."), Doc("b.docx", [w.title("B"), w.p("Fixed.")])],
    )
    stack.run()
    assert stack.state.failures() == []


def test_unreadable_file_is_dead_lettered_not_fatal(stack: Stack) -> None:
    write_corpus(stack.root, [text_doc("a.md", "Alpha."), text_doc("b.md", "Beta.")])
    (stack.root / "b.md").unlink()
    report = stack.run()
    assert (report.added, report.failed) == (1, 1)
    assert stack.state.failures()[0]["stage"] == "read"


def test_files_without_a_manifest_entry_are_never_indexed(stack: Stack) -> None:
    write_corpus(stack.root, [text_doc("a.md", "Listed.")])
    (stack.root / "secret.md").write_text("Unlisted secret text.", encoding="utf-8")
    assert stack.run().seen == 1
    assert not any("Unlisted" in c.text for c in retrieve(stack, "secret text", top_k=10).chunks)


def test_manifest_line_without_acl_is_skipped_and_fails_closed(stack: Stack) -> None:
    write_corpus(
        stack.root, [text_doc("a.md", "Listed."), text_doc("b.md", "Empty ACL doc.", acl=["x"])]
    )
    lines = (stack.root / "manifest.jsonl").read_text(encoding="utf-8").replace('["x"]', "[]")
    (stack.root / "manifest.jsonl").write_text(lines, encoding="utf-8")
    report = stack.run()
    assert report.seen == 1
    assert retrieve(stack, "empty acl doc", top_k=10).chunks[0].uri == "a.md"


def test_authoring_trap_metadata_never_reaches_the_index(stack: Stack) -> None:
    write_corpus(
        stack.root, [text_doc("a.md", "Alpha.", extra={"trap": ["injection"], "sha256": "abc"})]
    )
    stack.run()
    payloads = [
        (p.payload or {})
        for p in stack.store._client.scroll("chunks", limit=10, with_payload=True)[0]
    ]
    assert payloads and all("trap" not in p and "sha256" not in p for p in payloads)


def test_versions_in_a_series_are_flagged_and_recomputed(stack: Stack) -> None:
    old = text_doc(
        "archive/p-2024.md",
        "Leave is 25 days.",
        series_id="hr/leave",
        version="2024",
        effective_date="2024-04-01",
    )
    new = text_doc(
        "p.md",
        "Leave is 27 days.",
        series_id="hr/leave",
        version="2025",
        effective_date="2025-04-01",
    )
    write_corpus(stack.root, [old, new])
    report = stack.run()
    assert report.superseded_changes == 1
    assert [c.uri for c in retrieve(stack, "leave days", top_k=5).chunks] == ["p.md"]
    both = retrieve(stack, "leave days", top_k=5, current_only=False).chunks
    assert {c.uri for c in both} == {"p.md", "archive/p-2024.md"}
    assert next(c for c in both if c.uri == "archive/p-2024.md").is_current is False
    # removing the newer version makes the older one current again
    write_corpus(stack.root, [old])
    stack.run()
    assert [c.uri for c in retrieve(stack, "leave days").chunks] == ["archive/p-2024.md"]


def test_region_variants_do_not_supersede_each_other(stack: Stack) -> None:
    uk = text_doc(
        "uk.md",
        "UK leave is 27 days.",
        series_id="hr/leave",
        version="2025",
        effective_date="2025-04-01",
        region="UK",
    )
    us = text_doc(
        "us.md",
        "US leave is 15 days.",
        series_id="hr/leave",
        version="2025",
        effective_date="2025-04-01",
        region="US",
    )
    write_corpus(stack.root, [uk, us])
    assert stack.run().superseded_changes == 0
    assert {c.uri for c in retrieve(stack, "leave days").chunks} == {"uk.md", "us.md"}


def test_a_source_never_tombstones_another_sources_documents(tmp_path: Path) -> None:
    a_root, b_root = tmp_path / "a", tmp_path / "b"
    write_corpus(a_root, [text_doc("x.md", "From source A.")])
    write_corpus(b_root, [text_doc("x.md", "From source B.")])
    first = Stack(a_root, source="a")
    second = Stack(b_root, source="b", store=first.store, state=first.state)
    first.run()
    second.run()
    report = first.run()
    assert report.deleted == 0
    assert first.state.counts()["documents_active"] == 2
    first.close()


def test_near_identical_documents_are_recorded_but_both_stay_indexed(stack: Stack) -> None:
    body = "The quick brown fox jumps over the lazy dog near the river bank today. " * 12
    write_corpus(
        stack.root,
        [
            text_doc("a.md", body),
            text_doc("copy.md", body + "Circulated."),
            text_doc("other.md", "Completely different words about VPN timeouts and badges. " * 12),
        ],
    )
    report = stack.run()
    assert len(report.near_duplicates) == 1
    assert stack.state.counts()["documents_active"] == 3
    assert {c.uri for c in retrieve(stack, "quick brown fox", top_k=10).chunks} >= {
        "a.md",
        "copy.md",
    }


def test_simhash_distance_behaviour() -> None:
    base = "the quick brown fox jumps over the lazy dog " * 20
    assert hamming(simhash(base), simhash(base)) == 0
    assert hamming(simhash(base), simhash(base + "one extra sentence")) < 10
    assert hamming(simhash(base), simhash("vpn sessions time out after twelve hours " * 20)) > 15


def test_changing_the_embedder_is_refused(tmp_path: Path) -> None:
    write_corpus(tmp_path / "c", [text_doc("a.md", "Alpha.")])
    first = Stack(tmp_path / "c", embedder=HashingEmbedder(256))
    first.run()
    second = Stack(
        tmp_path / "c", store=first.store, state=first.state, embedder=HashingEmbedder(128)
    )
    with pytest.raises(EmbedderMismatchError):
        second.run()
    first.close()


def test_changing_the_chunk_strategy_reindexes(tmp_path: Path) -> None:
    write_corpus(tmp_path / "c", [text_doc("a.md", "Alpha beta gamma. " * 40)])
    first = Stack(
        tmp_path / "c", cfg=ChunkConfig(strategy="recursive", max_words=40, overlap_words=5)
    )
    first.run()
    second = Stack(
        tmp_path / "c",
        cfg=ChunkConfig(strategy="fixed", max_words=40, overlap_words=5),
        store=first.store,
        state=first.state,
    )
    report = second.run()
    assert report.updated == 1
    assert first.store.count() == len(first.state.chunk_ids(first.state.active_doc_ids().pop()))
    first.close()


def test_parent_child_parents_are_stored_and_resolvable(tmp_path: Path) -> None:
    items = [w.title("T"), w.h1("Sec")] + [
        w.p(f"Sentence number {i} about leave policy details.") for i in range(60)
    ]
    write_corpus(tmp_path / "c", [Doc("a.md", items)])
    s = Stack(
        tmp_path / "c",
        cfg=ChunkConfig(
            strategy="parent_child", max_words=40, overlap_words=0, parent_max_words=120
        ),
    )
    s.run()
    result = retrieve(s, "leave policy details", top_k=3)
    assert result.chunks and all(c.parent_id for c in result.chunks)
    parent_text, _ = s.state.get_parent(result.chunks[0].parent_id or "") or ("", "")
    assert result.chunks[0].text.split(".")[0] in parent_text
    s.close()


def test_final_access_check_rejects_hits_the_store_should_not_have_returned(
    stack: Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_corpus(
        stack.root, [text_doc("hr.md", "Salary bands are confidential.", acl=["group:hr"])]
    )
    stack.run()
    real_query = stack.store.query

    def leaky(vector: Sequence[float], top_k: int, flt: QueryFilter) -> list[Hit]:
        # simulate a lagging store: payload says "everyone", the source of truth says HR only
        hits = real_query(vector, top_k, QueryFilter(principals=HR, current_only=False))
        return [
            Hit(id=h.id, score=h.score, payload={**h.payload, "acl_principals": ["*"]})
            for h in hits
        ]

    monkeypatch.setattr(stack.store, "query", leaky)
    result = retrieve(stack, "salary bands", ALL)
    assert result.chunks == [] and result.acl_dropped == 1


def test_retrieval_requires_the_public_principal(stack: Stack) -> None:
    write_corpus(stack.root, [text_doc("a.md", "Alpha.")])
    stack.run()
    with pytest.raises(ValueError, match="public principal"):
        retrieve(stack, "alpha", frozenset({"group:all-staff"}))


def test_acl_allows_helper() -> None:
    assert acl_allows(("group:hr",), frozenset({"*", "group:hr"}))
    assert not acl_allows(("group:hr",), frozenset({"*"}))
