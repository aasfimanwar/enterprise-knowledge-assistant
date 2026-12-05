from __future__ import annotations

import json
from typing import Any

import pytest

from eka.ingestion.state import KeywordIndexUnavailableError, StateDb
from eka.retrieval.keyword import Bm25Retriever, fts_query

PUBLIC = "*"


def add_doc(
    state: StateDb,
    doc_id: str,
    texts: list[str],
    *,
    acl: tuple[str, ...] = ("*",),
    department: str = "hr",
    is_current: bool = True,
    status: str = "active",
    title: str | None = None,
) -> None:
    title = title or f"Doc {doc_id}"
    rows = []
    for i, text in enumerate(texts):
        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "uri": f"{doc_id}.md",
            "title": title,
            "locator": f"p{i}",
            "text": text,
            "department": department,
            "sensitivity": "internal",
            "source": "s",
            "version": None,
            "parent_id": None,
        }
        rows.append((f"{doc_id}-c{i}", title, text, json.dumps(payload)))
    with state.transaction() as conn:
        conn.execute(
            "INSERT INTO documents (doc_id, source, uri, title, doc_type, content_hash, meta_hash, "
            "department, sensitivity, acl_json, last_modified, status, is_current, last_synced) "
            "VALUES (?, 's', ?, ?, 'md', 'h', 'm', ?, 'internal', ?, 't', ?, ?, 't')",
            (
                doc_id,
                f"{doc_id}.md",
                title,
                department,
                json.dumps(sorted(acl)),
                status,
                int(is_current),
            ),
        )
        state.keyword_replace(conn, doc_id, rows)


@pytest.fixture
def state() -> StateDb:
    s = StateDb()
    add_doc(s, "leave", ["Employees receive 29 days of annual leave each year."])
    add_doc(s, "pay", ["Salary bands for directors are reviewed annually."], acl=("group:hr",))
    add_doc(s, "old", ["Employees receive 25 days of annual leave."], is_current=False)
    add_doc(s, "fin", ["Annual leave carry over is handled by finance."], department="finance")
    return s


def ids(hits: list[Any]) -> list[str]:
    return [h.chunk_id for h in hits]


def test_acl_is_applied_in_the_query(state: StateDb) -> None:
    q = fts_query("salary bands directors")
    assert ids(state.keyword_search(q, frozenset({PUBLIC}), 10)) == []
    assert ids(state.keyword_search(q, frozenset({PUBLIC, "group:hr"}), 10)) == ["pay-c0"]


def test_superseded_documents_are_hidden_unless_asked_for(state: StateDb) -> None:
    q = fts_query("annual leave days")
    default = ids(state.keyword_search(q, frozenset({PUBLIC}), 10))
    assert "old-c0" not in default and "leave-c0" in default
    everything = ids(state.keyword_search(q, frozenset({PUBLIC}), 10, current_only=False))
    assert "old-c0" in everything


def test_department_filter(state: StateDb) -> None:
    q = fts_query("annual leave")
    hits = state.keyword_search(q, frozenset({PUBLIC}), 10, departments=("finance",))
    assert ids(hits) == ["fin-c0"]


def test_the_rarer_matching_document_ranks_first_and_scores_are_positive(state: StateDb) -> None:
    hits = state.keyword_search(fts_query("29 days annual leave"), frozenset({PUBLIC}), 10)
    assert ids(hits)[0] == "leave-c0"
    assert all(h.score > 0 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_limit_is_applied_after_filtering(state: StateDb) -> None:
    hits = state.keyword_search(fts_query("annual leave"), frozenset({PUBLIC}), 1)
    assert len(hits) == 1


def test_deleted_or_replaced_documents_leave_no_keyword_rows(state: StateDb) -> None:
    with state.transaction() as conn:
        state.keyword_delete_doc(conn, "leave")
    assert "leave-c0" not in ids(
        state.keyword_search(fts_query("29 days"), frozenset({PUBLIC}), 10)
    )
    with state.transaction() as conn:
        state.keyword_replace(
            conn, "fin", [("fin-new", "T", "completely different words", json.dumps({}))]
        )
    # four documents of one chunk each: one removed, one replaced one-for-one
    assert state.keyword_count() == 3
    payloads = state._conn.execute("SELECT COUNT(*) FROM chunk_payloads").fetchone()[0]
    assert payloads == 3


def test_a_tombstoned_document_is_not_returned(state: StateDb) -> None:
    with state.transaction() as conn:
        conn.execute("UPDATE documents SET status = 'deleted' WHERE doc_id = 'leave'")
    assert "leave-c0" not in ids(
        state.keyword_search(fts_query("29 days"), frozenset({PUBLIC}), 10)
    )


def test_fts_query_quotes_every_term_and_drops_function_words() -> None:
    assert (
        fts_query("How many days of annual leave do I get?")
        == '"many" OR "days" OR "annual" OR "leave" OR "get"'
    )
    assert fts_query("the of and") == '"the" OR "of" OR "and"'  # all stopwords: keep them
    assert fts_query("") == ""
    assert fts_query("leave leave Leave") == '"leave"'


@pytest.mark.parametrize(
    "hostile",
    ['" OR NOT * (', "text: secret NEAR(a b)", "'; DROP TABLE documents; --", "a* -b ^c", "\\"],
)
def test_hostile_query_text_cannot_break_the_match_expression(state: StateDb, hostile: str) -> None:
    state.keyword_search(fts_query(hostile), frozenset({PUBLIC}), 5)  # must not raise
    assert state.keyword_count() == 4


def test_retriever_requires_the_public_principal_and_reports_stage_time(state: StateDb) -> None:
    retriever = Bm25Retriever(state)
    with pytest.raises(ValueError, match="public principal"):
        retriever.retrieve("annual leave", frozenset({"user:x"}))
    result = retriever.retrieve("annual leave days", frozenset({PUBLIC}), 3)
    assert result.chunks and result.acl_dropped == 0
    assert result.timings_ms["keyword_search"] >= 0
    assert retriever.describe()["retriever"] == "bm25-v1"


def test_a_build_without_fts5_fails_clearly(state: StateDb) -> None:
    state.keyword_enabled = False
    with pytest.raises(KeywordIndexUnavailableError, match="FTS5"):
        state.keyword_search('"x"', frozenset({PUBLIC}), 5)


def test_an_index_built_before_keyword_search_existed_fails_with_instructions() -> None:
    old = StateDb()
    with old.transaction() as conn:
        conn.execute("INSERT INTO chunks (chunk_id, doc_id, ordinal) VALUES ('c', 'd', 0)")
    with pytest.raises(KeywordIndexUnavailableError, match="run `eka ingest` again"):
        Bm25Retriever(old)
    Bm25Retriever(StateDb())  # an empty index is fine: nothing to search yet
