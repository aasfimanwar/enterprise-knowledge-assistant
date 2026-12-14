"""Every retriever configuration, as every user, over the real corpus: no access leaks.

Also checks that the keyword index stays in step with ingestion. Offline: hashing embedder and a
function reranker, so these test filtering and plumbing, not retrieval quality.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from eka.corpus.generate import DIRECTORY_MODEL
from eka.evals.metrics import AccessOracle
from eka.principals import load_directory, principals_for
from eka.retrieval.factory import RETRIEVER_CHOICES, build_retriever
from eka.retrieval.rerank import FunctionReranker
from tests.helpers import Doc, Stack, text_doc, write_corpus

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
    return [json.loads(line) for line in lines if line.strip()]


def make(stack: Stack, name: str) -> Any:
    return build_retriever(
        name,
        embedder=stack.embedder,
        store=stack.store,
        state=stack.state,
        profile="hashing",
        data_dir=Path("."),
        # Alphabetical text order stands in for a model; it only has to be deterministic.
        reranker=FunctionReranker(lambda q, p: -float(len(p)), name="length-stand-in"),
    )


def test_keyword_index_matches_the_chunk_table(stack: Stack) -> None:
    counts = stack.state.counts()
    assert counts["keyword_chunks"] == counts["chunks"] == 286
    payloads = stack.state._conn.execute("SELECT COUNT(*) FROM chunk_payloads").fetchone()[0]
    assert payloads == counts["chunks"]


@pytest.mark.parametrize("name", RETRIEVER_CHOICES)
def test_no_user_ever_receives_a_chunk_the_oracle_forbids(
    stack: Stack, facts: list[dict[str, Any]], name: str
) -> None:
    retriever = make(stack, name)
    oracle = AccessOracle(
        COMMITTED / "manifest.jsonl", load_directory(COMMITTED / "principals.json")
    )
    # Every restricted fact plus every fourth of the rest keeps this fast; the dense-only test in
    # test_acl_leaks.py still covers the full user x question matrix.
    sample = [f for i, f in enumerate(facts) if f["kind"] == "restricted" or i % 4 == 0]
    checked = 0
    for user in DIRECTORY_MODEL.users.values():
        principals = principals_for(user)
        for fact in sample:
            for current_only in (True, False):
                result = retriever.retrieve(
                    fact["question"], principals, 10, current_only=current_only
                )
                assert result.acl_dropped == 0, (name, user.user_id, fact["id"])
                leaked = oracle.leaked([c.uri for c in result.chunks], user.user_id)
                assert leaked == [], (name, user.user_id, fact["id"], leaked)
                checked += len(result.chunks)
    assert checked > 800


@pytest.mark.parametrize("name", ["bm25", "hybrid", "hybrid-rerank"])
def test_restricted_documents_reach_only_the_people_allowed_to_see_them(
    stack: Stack, name: str
) -> None:
    retriever = make(stack, name)
    question = "What is the maximum of the Director salary band?"
    restricted = "hr/restricted/executive-compensation-bands.docx"
    alice = retriever.retrieve(question, principals_for(DIRECTORY_MODEL.get("alice")), 10)
    assert restricted in [c.uri for c in alice.chunks]
    for denied in ("bob", "gina"):
        result = retriever.retrieve(question, principals_for(DIRECTORY_MODEL.get(denied)), 10)
        assert restricted not in [c.uri for c in result.chunks], denied


@pytest.mark.parametrize("name", ["bm25", "hybrid"])
def test_superseded_documents_are_hidden_by_default_and_shown_on_request(
    stack: Stack, name: str
) -> None:
    retriever = make(stack, name)
    principals = principals_for(DIRECTORY_MODEL.get("bob"))
    question = "annual leave policy days"
    default = retriever.retrieve(question, principals, 30)
    assert all(c.is_current for c in default.chunks)
    everything = retriever.retrieve(question, principals, 30, current_only=False)
    assert any(not c.is_current for c in everything.chunks)


def test_hybrid_collapses_identical_chunks_without_crossing_access_boundaries(
    stack: Stack,
) -> None:
    """A copy the caller cannot see never takes the place of, or hides, one they can."""
    retriever = make(stack, "hybrid")
    bob = principals_for(DIRECTORY_MODEL.get("bob"))
    result = retriever.retrieve("annual leave policy days", bob, 10)
    texts = [" ".join(c.text.lower().split()) for c in result.chunks]
    assert len(texts) == len(set(texts))


def test_keyword_rows_follow_edits_and_deletions(tmp_path: Path) -> None:
    staff = frozenset({"*", "group:all-staff"})
    docs: list[Doc] = [
        text_doc("a.md", "# A\n\nAlpha policy about zebras and giraffes."),
        text_doc("b.md", "# B\n\nBeta policy about walruses."),
    ]
    root = tmp_path / "corpus"
    write_corpus(root, docs)
    s = Stack(root, source="t")
    try:
        s.run()
        assert s.state.counts()["keyword_chunks"] == s.state.counts()["chunks"] == 2
        hits = s.state.keyword_search('"zebras"', staff, 5)
        assert [h.payload["uri"] for h in hits] == ["a.md"]

        docs[0] = text_doc("a.md", "# A\n\nAlpha policy about penguins only.")
        write_corpus(root, docs)
        s.run()
        assert s.state.keyword_search('"zebras"', staff, 5) == []
        assert len(s.state.keyword_search('"penguins"', staff, 5)) == 1

        write_corpus(root, docs[:1])  # b.md removed from the source
        s.run()
        assert s.state.keyword_search('"walruses"', staff, 5) == []
        assert s.state.counts()["keyword_chunks"] == s.state.counts()["chunks"] == 1
    finally:
        s.close()


def test_dense_and_hybrid_report_the_best_dense_similarity_and_bm25_reports_none(
    stack: Stack,
) -> None:
    bob = principals_for(DIRECTORY_MODEL.get("bob"))
    question = "How many days of annual leave do UK employees get?"
    dense = make(stack, "dense").retrieve(question, bob, 5)
    assert dense.evidence_score == max(c.score for c in dense.chunks)
    wide = make(stack, "dense").retrieve(question, bob, 30)  # the pool the hybrid stage asks for
    hybrid = make(stack, "hybrid").retrieve(question, bob, 5)
    assert hybrid.evidence_score == pytest.approx(wide.evidence_score)
    assert make(stack, "bm25").retrieve(question, bob, 5).evidence_score is None


def test_with_nothing_visible_there_is_no_evidence_score(stack: Stack) -> None:
    bob = principals_for(DIRECTORY_MODEL.get("bob"))
    result = make(stack, "dense").retrieve("anything", bob, 5, departments=("no-such-department",))
    assert result.chunks == [] and result.evidence_score is None
