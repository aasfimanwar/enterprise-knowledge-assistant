from __future__ import annotations

from pathlib import Path

import pytest

from eka.vectorstore.base import EmbedderMismatchError, IndexSpec, QueryFilter, VectorRecord
from eka.vectorstore.qdrant_local import QdrantLocalStore

SPEC = IndexSpec("model-a", "runtime 1", 4)


def rec(
    i: int, vec: list[float], acl: list[str], *, current: bool = True, dept: str = "hr"
) -> VectorRecord:
    return VectorRecord(
        id=f"{i:032x}",
        vector=vec,
        payload={
            "doc_id": f"d{i}",
            "acl_principals": acl,
            "is_current": current,
            "department": dept,
        },
    )


@pytest.fixture
def store() -> QdrantLocalStore:
    s = QdrantLocalStore(None)
    s.ensure_index(SPEC)
    s.upsert(
        [
            rec(1, [1, 0, 0, 0], ["group:hr"]),
            rec(2, [0.9, 0.1, 0, 0], ["*"]),
            rec(3, [0.8, 0.2, 0, 0], ["group:finance", "user:bob"], current=False),
            rec(4, [0.7, 0.3, 0, 0], ["group:finance"], dept="finance"),
        ]
    )
    return s


def ids(
    store: QdrantLocalStore,
    principals: set[str],
    current_only: bool = True,
    departments: tuple[str, ...] | None = None,
) -> list[str]:
    flt = QueryFilter(
        principals=frozenset(principals), current_only=current_only, departments=departments
    )
    return [h.payload["doc_id"] for h in store.query([1, 0, 0, 0], 10, flt)]


def test_public_documents_are_visible_to_everyone(store: QdrantLocalStore) -> None:
    assert ids(store, {"*"}) == ["d2"]


def test_group_and_user_principals_both_match(store: QdrantLocalStore) -> None:
    assert ids(store, {"*", "group:hr"}) == ["d1", "d2"]
    assert ids(store, {"*", "user:bob"}, current_only=False) == ["d2", "d3"]
    assert ids(store, {"*", "group:finance"}) == ["d2", "d4"]


def test_no_matching_principal_means_no_results(store: QdrantLocalStore) -> None:
    assert ids(store, {"group:nobody"}) == []


def test_superseded_documents_are_hidden_by_default(store: QdrantLocalStore) -> None:
    assert "d3" not in ids(store, {"*", "user:bob"})
    assert "d3" in ids(store, {"*", "user:bob"}, current_only=False)


def test_department_filter(store: QdrantLocalStore) -> None:
    assert ids(store, {"*", "group:finance", "group:hr"}, departments=("finance",)) == ["d4"]


def test_upsert_is_idempotent_and_delete_removes(store: QdrantLocalStore) -> None:
    before = store.count()
    store.upsert([rec(1, [1, 0, 0, 0], ["group:hr"])])
    assert store.count() == before
    store.delete([f"{1:032x}"])
    assert store.count() == before - 1
    assert "d1" not in ids(store, {"*", "group:hr"})


def test_set_current_flips_visibility(store: QdrantLocalStore) -> None:
    store.set_current([f"{3:032x}"], True, None)
    assert "d3" in ids(store, {"*", "user:bob"})
    store.set_current([f"{1:032x}"], False, "d9")
    assert "d1" not in ids(store, {"*", "group:hr"})


def test_hit_ids_are_chunk_ids(store: QdrantLocalStore) -> None:
    hit = store.query([1, 0, 0, 0], 1, QueryFilter(principals=frozenset({"*", "group:hr"})))[0]
    assert hit.id == f"{1:032x}"


def test_embedder_guard_refuses_a_different_model_or_dimension(tmp_path: Path) -> None:
    s = QdrantLocalStore(tmp_path / "idx")
    s.ensure_index(SPEC)
    s.ensure_index(
        IndexSpec("model-a", "runtime 2", 4)
    )  # runtime may change; model and dim may not
    with pytest.raises(EmbedderMismatchError, match="model-b"):
        s.ensure_index(IndexSpec("model-b", "runtime 1", 4))
    with pytest.raises(EmbedderMismatchError):
        s.ensure_index(IndexSpec("model-a", "runtime 1", 8))
    s.close()


def test_index_persists_across_reopen_and_keeps_the_guard(tmp_path: Path) -> None:
    path = tmp_path / "idx"
    first = QdrantLocalStore(path)
    first.ensure_index(SPEC)
    first.upsert([rec(1, [1, 0, 0, 0], ["*"])])
    first.close()
    second = QdrantLocalStore(path)
    second.ensure_index(SPEC)
    assert second.count() == 1
    with pytest.raises(EmbedderMismatchError):
        second.ensure_index(IndexSpec("other", "x", 4))
    second.close()


def test_empty_store_counts_zero() -> None:
    assert QdrantLocalStore(None).count() == 0
