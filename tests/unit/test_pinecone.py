"""The Pinecone adapter against a fake REST API (ADR-023). No network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from eka.llm.budget import RequestBudget
from eka.vectorstore.base import (
    EmbedderMismatchError,
    IndexSpec,
    QueryFilter,
    VectorRecord,
    VectorStoreError,
)
from eka.vectorstore.pinecone import PineconeStore
from tests.pinecone_fake import FakePinecone

SPEC = IndexSpec("stand-in", "test", 2)
FILTER = QueryFilter(principals=frozenset({"*", "group:hr"}))


def record(chunk_id: str, acl: list[str], current: bool = True) -> VectorRecord:
    payload = {
        "doc_id": f"doc-{chunk_id}",
        "department": "hr",
        "acl_principals": acl,
        "is_current": current,
        "text": "secret text",
        "title": "secret title",
        "uri": "hr/secret.md",
        "locator": "p1",
    }
    return VectorRecord(id=chunk_id, vector=[1.0, 0.0], payload=payload)


def make(fake: FakePinecone, **kw: object) -> PineconeStore:
    store = PineconeStore(
        SecretStr("pc-test-key"),
        index_name="eka-lite",
        namespace="manual",
        transport=fake,
        sleep=lambda _s: None,
        **kw,  # type: ignore[arg-type]
    )
    store.ensure_index(SPEC)
    return store


def test_only_filter_metadata_is_sent_never_text_or_names() -> None:
    fake = FakePinecone(dim=2)
    make(fake).upsert([record("a", ["*"])])
    (sent,) = fake.bodies("/vectors/upsert")[0]["vectors"]
    assert set(sent["metadata"]) == {"acl_principals", "is_current", "department", "doc_id"}
    assert "secret" not in json.dumps(fake.bodies("/vectors/upsert"))


def test_every_query_filters_by_principals_with_positive_operators_only() -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    store.upsert([record("a", ["*"]), record("b", ["group:finance"])])
    hits = store.query([1.0, 0.0], 5, FILTER)
    assert [h.id for h in hits] == ["a"]
    (body,) = fake.bodies("/query")
    assert {"acl_principals": {"$in": ["*", "group:hr"]}} in body["filter"]["$and"]
    assert {"is_current": {"$eq": True}} in body["filter"]["$and"]
    text = json.dumps(body)
    assert "$ne" not in text
    assert "$nin" not in text
    assert body["includeValues"] is False


def test_department_scope_and_superseded_switch() -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    store.upsert([record("a", ["*"], current=False)])
    assert store.query([1.0, 0.0], 5, FILTER) == []
    flt = QueryFilter(principals=FILTER.principals, current_only=False, departments=("hr",))
    assert [h.id for h in store.query([1.0, 0.0], 5, flt)] == ["a"]
    assert {"department": {"$in": ["hr"]}} in fake.bodies("/query")[-1]["filter"]["$and"]


def test_no_principals_means_no_call() -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    assert store.query([1.0, 0.0], 5, QueryFilter(principals=frozenset())) == []
    assert fake.bodies("/query") == []


def test_set_current_delete_count_and_clear() -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    store.delete(["nothing-yet"])  # a namespace that does not exist yet is not an error
    store.clear()
    store.upsert([record("a", ["*"]), record("b", ["*"])])
    store.set_current(["a"], False, "doc-b")
    assert [h.id for h in store.query([1.0, 0.0], 5, FILTER)] == ["b"]
    assert store.count() == 2
    store.delete(["b"])
    assert store.count() == 1
    store.clear()
    assert store.count() == 0


def test_large_writes_are_batched() -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    store.upsert([record(f"c{i}", ["*"]) for i in range(250)])
    assert [len(b["vectors"]) for b in fake.bodies("/vectors/upsert")] == [100, 100, 50]
    store.delete([f"c{i}" for i in range(1500)])
    assert [len(b["ids"]) for b in fake.bodies("/vectors/delete")] == [1000, 500]


def test_the_api_version_is_pinned_and_the_key_travels_only_in_a_header() -> None:
    fake = FakePinecone(dim=2)
    make(fake).query([1.0, 0.0], 1, FILTER)
    for _method, _path, headers, body in fake.calls:
        assert headers["X-Pinecone-Api-Version"] == "2026-04"
        assert headers["Api-Key"] == "pc-test-key"
        assert "pc-test-key" not in json.dumps(body)


@pytest.mark.parametrize("status", [429, 503])
def test_transient_errors_are_retried_a_bounded_number_of_times_then_fail(status: int) -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    fake.fail_with = [status] * 2
    assert store.query([1.0, 0.0], 1, FILTER) == []
    fake.fail_with = [status] * 10
    before = len(fake.calls)
    with pytest.raises(VectorStoreError):
        store.query([1.0, 0.0], 1, FILTER)
    assert len(fake.calls) - before == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_other_errors_fail_at_once(status: int) -> None:
    fake = FakePinecone(dim=2)
    store = make(fake)
    fake.fail_with = [status]
    before = len(fake.calls)
    with pytest.raises(VectorStoreError):
        store.query([1.0, 0.0], 1, FILTER)
    assert len(fake.calls) - before == 1


def test_the_daily_request_limit_stops_calls_before_they_are_made(tmp_path: Path) -> None:
    fake = FakePinecone(dim=2)
    budget = RequestBudget(tmp_path / "b.json", {"pinecone": 2})
    store = make(fake, budget=budget)  # ensure_index is the first call
    store.query([1.0, 0.0], 1, FILTER)
    before = len(fake.calls)
    with pytest.raises(VectorStoreError, match="daily"):
        store.query([1.0, 0.0], 1, FILTER)
    assert len(fake.calls) == before


@pytest.mark.parametrize(
    "fake", [FakePinecone(dim=3), FakePinecone(dim=2, metric="dotproduct")], ids=["dim", "metric"]
)
def test_an_index_of_the_wrong_shape_is_refused(fake: FakePinecone) -> None:
    with pytest.raises(EmbedderMismatchError):
        make(fake)


def test_an_index_that_is_not_ready_is_refused() -> None:
    fake = FakePinecone(dim=2)
    fake.ready = False
    with pytest.raises(VectorStoreError, match="not ready"):
        make(fake)


def test_another_embedder_cannot_use_the_same_namespace(tmp_path: Path) -> None:
    meta = tmp_path / "pinecone.json"
    make(FakePinecone(dim=2), meta_path=meta)
    other = PineconeStore(
        SecretStr("k"),
        index_name="eka-lite",
        namespace="manual",
        transport=FakePinecone(dim=2),
        meta_path=meta,
    )
    with pytest.raises(EmbedderMismatchError):
        other.ensure_index(IndexSpec("another-model", "test", 2))


def test_nothing_works_before_ensure_index() -> None:
    store = PineconeStore(SecretStr("k"), index_name="i", namespace="n", transport=FakePinecone())
    with pytest.raises(VectorStoreError):
        store.count()
