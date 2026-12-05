from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from eka.retrieval.baseline import RetrievalResult, RetrievedChunk
from eka.retrieval.factory import RETRIEVER_CHOICES, RetrieverSettings, build_retriever
from eka.retrieval.hybrid import HybridRetriever, collapse_duplicates, rrf_fuse
from eka.retrieval.rerank import FunctionReranker


def chunk(cid: str, text: str | None = None, **kw: Any) -> RetrievedChunk:
    base = RetrievedChunk(
        chunk_id=cid,
        score=0.0,
        text=text if text is not None else f"text of {cid}",
        doc_id=f"d-{cid}",
        uri=f"{cid}.md",
        title=cid,
        locator="p1",
        version=None,
        department="hr",
        sensitivity="internal",
        source="s",
        is_current=True,
        parent_id=None,
    )
    return replace(base, **kw)


class Stage:
    def __init__(self, chunks: list[RetrievedChunk], name: str, dropped: int = 0) -> None:
        self.chunks = chunks
        self.name = name
        self.dropped = dropped
        self.calls: list[tuple[int, bool, Any]] = []

    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult:
        self.calls.append((top_k, current_only, departments))
        return RetrievalResult(
            self.chunks[:top_k], acl_dropped=self.dropped, timings_ms={"work": 1.0}
        )

    def describe(self) -> dict[str, Any]:
        return {"retriever": self.name}


def test_rrf_scores_by_reciprocal_rank_and_rewards_agreement() -> None:
    a, b, c = chunk("a"), chunk("b"), chunk("c")
    fused = rrf_fuse([[a, b], [b, c]], k=60)
    scores = {x.chunk_id: x.score for x in fused}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert [x.chunk_id for x in fused] == ["b", "a", "c"]


def test_rrf_ties_break_by_chunk_id_and_inputs_are_not_mutated() -> None:
    a, b = chunk("a"), chunk("b")
    fused = rrf_fuse([[b], [a]], k=60)  # both rank 1 in their own list
    assert [x.chunk_id for x in fused] == ["a", "b"]
    assert a.score == 0.0  # replace() made copies


def test_collapse_keeps_the_best_ranked_copy_and_ignores_case_and_spacing() -> None:
    first = chunk("x1", "Annual leave is 29 days.")
    copy = chunk("x2", "annual   leave is 29\ndays.")
    other = chunk("y", "Something else")
    kept, removed = collapse_duplicates([first, other, copy])
    assert [c.chunk_id for c in kept] == ["x1", "y"] and removed == 1


def test_hybrid_asks_each_stage_for_the_pool_and_returns_top_k() -> None:
    dense = Stage([chunk("a"), chunk("b"), chunk("c")], "dense")
    kw = Stage([chunk("c"), chunk("d")], "kw")
    h = HybridRetriever(dense, kw, pool=7, collapse=False)
    out = h.retrieve("q", frozenset({"*"}), top_k=2, current_only=False, departments=("hr",))
    assert dense.calls == [(7, False, ("hr",))] and kw.calls == [(7, False, ("hr",))]
    assert [c.chunk_id for c in out.chunks] == ["c", "a"]  # c is in both lists
    assert {"dense_work", "bm25_work", "fuse"} <= set(out.timings_ms)


def test_hybrid_sums_access_drops_from_both_stages() -> None:
    h = HybridRetriever(Stage([chunk("a")], "d", dropped=1), Stage([chunk("b")], "k", dropped=2))
    assert h.retrieve("q", frozenset({"*"})).acl_dropped == 3


def test_collapse_happens_before_truncation_so_copies_do_not_use_slots() -> None:
    copies = [chunk("a", "same"), chunk("b", "same"), chunk("c", "same")]
    distinct = [chunk("d", "different")]
    h = HybridRetriever(Stage(copies + distinct, "d"), Stage([], "k"), collapse=True)
    out = h.retrieve("q", frozenset({"*"}), top_k=2)
    assert [c.chunk_id for c in out.chunks] == ["a", "d"] and out.collapsed == 2


def test_reranker_reorders_only_the_head_and_reports_its_time() -> None:
    chunks = [chunk(x, f"t-{x}") for x in "abcde"]
    reranker = FunctionReranker(lambda q, p: {"t-c": 9.0, "t-a": 1.0}.get(p, 0.0), name="fake-ce")
    h = HybridRetriever(
        Stage(chunks, "d"), Stage([], "k"), collapse=False, reranker=reranker, rerank_top_n=3
    )
    out = h.retrieve("q", frozenset({"*"}), top_k=4)
    # a, b, c were reranked (c first, then a, then b); d is outside the head and is dropped
    assert [c.chunk_id for c in out.chunks] == ["c", "a", "b"]
    assert out.chunks[0].score == 9.0 and "rerank" in out.timings_ms


def test_describe_records_everything_that_changes_results() -> None:
    plain = HybridRetriever(Stage([], "d"), Stage([], "k"), pool=11, rrf_k=40, collapse=False)
    assert plain.describe() == {
        "retriever": "hybrid-v1",
        "candidate_pool": 11,
        "rrf_k": 40,
        "collapse_duplicates": False,
    }
    full = HybridRetriever(
        Stage([], "d"), Stage([], "k"), reranker=FunctionReranker(lambda q, p: 0.0, name="m")
    )
    info = full.describe()
    assert info["retriever"] == "hybrid-rerank-v1" and info["reranker"] == "m"


def test_factory_builds_every_configuration_and_rejects_the_rest() -> None:
    from eka.embedding.hashing import HashingEmbedder
    from eka.ingestion.state import StateDb

    kwargs: dict[str, Any] = {
        "embedder": HashingEmbedder(),
        "store": object(),
        "state": StateDb(),
        "profile": "hashing",
        "data_dir": __import__("pathlib").Path("."),
    }
    fake = FunctionReranker(lambda q, p: 0.0)
    for name in RETRIEVER_CHOICES:
        r = build_retriever(name, reranker=fake, **kwargs)
        assert r.describe()["retriever"].startswith(("dense", "bm25", "hybrid"))
    nocollapse = build_retriever("hybrid-nocollapse", **kwargs)
    assert nocollapse.describe()["collapse_duplicates"] is False
    custom = build_retriever("hybrid", settings=RetrieverSettings(pool=9, rrf_k=10), **kwargs)
    assert custom.describe()["candidate_pool"] == 9 and custom.describe()["rrf_k"] == 10
    with pytest.raises(ValueError, match="unknown retriever"):
        build_retriever("magic", **kwargs)
    with pytest.raises(ValueError, match="offline-only"):
        build_retriever("hybrid-rerank", **kwargs)


def test_the_default_retriever_is_hybrid_without_the_reranker() -> None:
    from eka.retrieval.factory import DEFAULT_RETRIEVER

    assert DEFAULT_RETRIEVER == "hybrid"
