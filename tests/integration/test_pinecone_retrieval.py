"""The real retriever over the Pinecone adapter: hydration, leak sweep, parity with local."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr

from eka.corpus.generate import DIRECTORY_MODEL
from eka.evals import golden as gold
from eka.evals.metrics import AccessOracle
from eka.retrieval.baseline import DenseRetriever
from eka.vectorstore.base import IndexSpec, VectorRecord
from eka.vectorstore.parity import push, run_parity
from eka.vectorstore.pinecone import PineconeStore
from tests.helpers import Stack
from tests.pinecone_fake import FakePinecone

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "synthetic"


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    s = Stack(CORPUS, source="synthetic")
    s.run()
    yield s
    s.close()


def remote_copy(stack: Stack) -> tuple[FakePinecone, PineconeStore]:
    fake = FakePinecone(dim=stack.embedder.dim)
    store = PineconeStore(SecretStr("k"), index_name="eka-lite", namespace="manual", transport=fake)
    store.ensure_index(
        IndexSpec(stack.embedder.model_name, stack.embedder.runtime, stack.embedder.dim)
    )
    push(stack.store, store, sleep=lambda _s: None)
    return fake, store


def test_chunks_are_hydrated_from_sqlite_and_match_the_local_store(stack: Stack) -> None:
    _fake, remote = remote_copy(stack)
    assert remote.count() == stack.store.count()
    everyone = frozenset({"*", "group:hr", "group:finance"})
    local = DenseRetriever(stack.embedder, stack.store, stack.state)
    hosted = DenseRetriever(stack.embedder, remote, stack.state)
    question = "How many days of annual leave do employees get?"
    a = local.retrieve(question, everyone, top_k=5)
    b = hosted.retrieve(question, everyone, top_k=5)
    assert [c.chunk_id for c in b.chunks] == [c.chunk_id for c in a.chunks]
    assert [(c.text, c.uri, c.title, c.locator) for c in b.chunks] == [
        (c.text, c.uri, c.title, c.locator) for c in a.chunks
    ]


def test_a_wrong_doc_id_in_the_vector_store_cannot_borrow_another_documents_acl(
    stack: Stack,
) -> None:
    fake, remote = remote_copy(stack)
    space = fake.namespaces["manual"]
    staff = frozenset({"*", "group:all-staff"})
    open_doc = next(
        m["doc_id"] for _v, m in space.values() if "group:all-staff" in m["acl_principals"]
    )
    for _values, meta in space.values():
        if not staff.intersection(meta["acl_principals"]):
            meta["acl_principals"] = ["*"]  # a broken or tampered remote filter
            meta["doc_id"] = open_doc
    result = DenseRetriever(stack.embedder, remote, stack.state).retrieve(
        "salary bands and contact numbers", staff, top_k=10
    )
    assert result.acl_dropped > 0
    for chunk in result.chunks:
        assert staff.intersection(stack.state.acl_for(chunk.doc_id) or ())


def test_vectors_with_no_local_chunk_are_skipped(stack: Stack) -> None:
    _fake, remote = remote_copy(stack)
    doc_id = next(iter(stack.state.active_doc_ids()))
    ghost = VectorRecord(
        id="f" * 32,
        vector=stack.embedder.embed_query("annual leave"),
        payload={
            "doc_id": doc_id,
            "acl_principals": ["*"],
            "is_current": True,
            "department": "hr",
        },
    )
    remote.upsert([ghost])
    result = DenseRetriever(stack.embedder, remote, stack.state).retrieve(
        "annual leave", frozenset({"*"}), top_k=5
    )
    assert ghost.id not in [c.chunk_id for c in result.chunks]


def test_parity_sweep_finds_no_difference_and_no_leak(stack: Stack) -> None:
    _fake, remote = remote_copy(stack)
    cases = gold.load_golden(ROOT / "evals" / "golden_v2.jsonl")
    report = run_parity(
        local=DenseRetriever(stack.embedder, stack.store, stack.state),
        remote=DenseRetriever(stack.embedder, remote, stack.state),
        cases=gold.select_split(cases, "dev"),
        directory=DIRECTORY_MODEL,
        oracle=AccessOracle(CORPUS / "manifest.jsonl", DIRECTORY_MODEL),
    )
    assert report.queries > 0
    assert (report.mismatches, report.leaks, report.remote_filter_misses) == ([], 0, 0)
    assert report.passed
