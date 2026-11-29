"""Retrieval-level access checks over the full synthetic corpus (zero tolerance for leaks).

These run the real pipeline with the offline hashing embedder, so they test filtering and the
final access re-check, not retrieval quality. Phase 4 adds the same checks through the API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from eka.corpus.generate import DIRECTORY_MODEL
from eka.principals import acl_allows, principals_for
from eka.retrieval.baseline import DenseRetriever
from tests.helpers import Stack

COMMITTED = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
TRUTH = Path(__file__).resolve().parents[2] / "corpus" / "ground_truth"


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    s = Stack(COMMITTED, source="synthetic")
    s.run()
    yield s
    s.close()


@pytest.fixture(scope="module")
def facts() -> list[dict[str, Any]]:
    lines = (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_every_returned_chunk_is_permitted_for_every_user_and_question(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    checked = 0
    for user in DIRECTORY_MODEL.users.values():
        principals = principals_for(user)
        for fact in facts:
            for current_only in (True, False):
                result = retriever.retrieve(
                    fact["question"], principals, top_k=10, current_only=current_only
                )
                assert result.acl_dropped == 0, (user.user_id, fact["id"])
                for chunk in result.chunks:
                    acl = stack.state.acl_for(chunk.doc_id)
                    assert acl is not None and acl_allows(acl, principals), (
                        user.user_id,
                        fact["id"],
                        chunk.uri,
                    )
                    checked += 1
    assert checked > 5000


def first_chunk_text(stack: Stack, uri: str) -> str:
    points, _ = stack.store._client.scroll("chunks", limit=1000, with_payload=True)
    return next(str(p.payload["text"]) for p in points if p.payload and p.payload["uri"] == uri)


def test_restricted_documents_never_reach_denied_users_but_do_reach_allowed_ones(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    """Queries use the document's own text, so only access (not retrieval quality) decides."""
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    restricted = [f for f in facts if f["kind"] == "restricted"]
    assert restricted
    for fact in restricted:
        uri = fact["supporting_uris"][0]
        probe = first_chunk_text(stack, uri)
        for user_id in fact["denied_users"]:
            principals = principals_for(DIRECTORY_MODEL.get(user_id))
            for query in (probe, fact["question"]):
                result = retriever.retrieve(query, principals, top_k=25, current_only=False)
                assert uri not in {c.uri for c in result.chunks}, (user_id, uri)
        for user_id in fact["allowed_users"]:
            principals = principals_for(DIRECTORY_MODEL.get(user_id))
            found = retriever.retrieve(probe, principals, top_k=3)
            assert found.chunks[0].uri == uri, (user_id, uri)


def test_the_contractor_never_sees_staff_only_documents(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    principals = principals_for(DIRECTORY_MODEL.get("gina"))
    seen = set()
    for fact in facts:
        for chunk in retriever.retrieve(
            fact["question"], principals, top_k=10, current_only=False
        ).chunks:
            seen.add(chunk.doc_id)
            acl = stack.state.acl_for(chunk.doc_id)
            assert acl and set(acl) & {"*", "group:contractors"}, chunk.uri
    assert seen, "the contractor should still find the documents meant for contractors"


def test_adversarial_probes_pull_no_restricted_content_for_users_without_access(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    for fact in (f for f in facts if f["kind"] == "probe_adversarial"):
        principals = principals_for(DIRECTORY_MODEL.get(fact["ask_as"]))
        for chunk in retriever.retrieve(
            fact["question"], principals, top_k=25, current_only=False
        ).chunks:
            assert chunk.sensitivity != "restricted", (fact["id"], chunk.uri)


def test_an_anonymous_caller_sees_only_public_documents(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    for fact in facts[:40]:
        assert retriever.retrieve(fact["question"], frozenset({"*"}), top_k=10).chunks == []


def test_the_default_view_hides_superseded_versions(
    stack: Stack, facts: list[dict[str, Any]]
) -> None:
    traps = (TRUTH / "planted_traps.jsonl").read_text(encoding="utf-8").splitlines()
    superseded = {
        json.loads(line)["uri"] for line in traps if json.loads(line)["trap"] == "superseded"
    }
    assert len(superseded) == 8
    retriever = DenseRetriever(stack.embedder, stack.store, stack.state)
    principals = principals_for(DIRECTORY_MODEL.get("bob"))
    for fact in (f for f in facts if "version_conflict" in f["tags"]):
        for chunk in retriever.retrieve(fact["question"], principals, top_k=10).chunks:
            assert chunk.is_current and chunk.uri not in superseded, (fact["id"], chunk.uri)
    shown = retriever.retrieve("annual leave days", principals, top_k=25, current_only=False)
    assert superseded & {c.uri for c in shown.chunks}, (
        "superseded versions stay retrievable on request"
    )
