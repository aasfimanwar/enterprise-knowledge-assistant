"""Hybrid retrieval: dense + BM25 fused with reciprocal rank fusion, optional rerank.

Access filtering happens inside each first-stage retriever, so the candidate pool never contains
a chunk the caller may not see. Duplicates are collapsed after that, per caller (ADR-012): two
copies with different ACLs stay separate for people who can see only one of them.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Protocol

from eka.retrieval.baseline import RetrievalResult, RetrievedChunk
from eka.retrieval.rerank import Reranker

RRF_K = 60  # the constant from the original RRF paper; ADR-019 records why it is not tuned.


class FirstStage(Protocol):
    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult: ...

    def describe(self) -> dict[str, Any]: ...


def normalise_text(text: str) -> str:
    return " ".join(text.lower().split())


def collapse_duplicates(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], int]:
    """Keep the first (best ranked) chunk of each identical text."""
    seen: set[str] = set()
    kept: list[RetrievedChunk] = []
    for chunk in chunks:
        key = normalise_text(chunk.text)
        if key in seen:
            continue
        seen.add(key)
        kept.append(chunk)
    return kept, len(chunks) - len(kept)


def rrf_fuse(rankings: list[list[RetrievedChunk]], k: int = RRF_K) -> list[RetrievedChunk]:
    """Reciprocal rank fusion: score(c) = sum over lists of 1 / (k + rank). Ties break by id."""
    scores: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(chunk.chunk_id, chunk)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [replace(by_id[cid], score=scores[cid]) for cid in order]


class HybridRetriever:
    def __init__(
        self,
        dense: FirstStage,
        keyword: FirstStage,
        *,
        pool: int = 30,
        rrf_k: int = RRF_K,
        collapse: bool = True,
        reranker: Reranker | None = None,
        rerank_top_n: int = 20,
    ) -> None:
        self.dense = dense
        self.keyword = keyword
        self.pool = pool
        self.rrf_k = rrf_k
        self.collapse = collapse
        self.reranker = reranker
        self.rerank_top_n = rerank_top_n

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "retriever": "hybrid-rerank-v1" if self.reranker else "hybrid-v1",
            "candidate_pool": self.pool,
            "rrf_k": self.rrf_k,
            "collapse_duplicates": self.collapse,
        }
        if self.reranker:
            info["reranker"] = self.reranker.model_name
            info["rerank_top_n"] = self.rerank_top_n
        return info

    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult:
        dense = self.dense.retrieve(query, principals, self.pool, current_only, departments)
        keyword = self.keyword.retrieve(query, principals, self.pool, current_only, departments)
        t0 = time.perf_counter()
        fused = rrf_fuse([dense.chunks, keyword.chunks], self.rrf_k)
        collapsed = 0
        if self.collapse:
            fused, collapsed = collapse_duplicates(fused)
        timings = {f"dense_{k}": v for k, v in dense.timings_ms.items()}
        timings.update({f"bm25_{k}": v for k, v in keyword.timings_ms.items()})
        timings["fuse"] = (time.perf_counter() - t0) * 1000
        if self.reranker is not None and fused:
            t1 = time.perf_counter()
            head = fused[: self.rerank_top_n]
            scores = self.reranker.score(query, [c.text for c in head])
            ranked = sorted(zip(head, scores, strict=True), key=lambda p: (-p[1], p[0].chunk_id))
            fused = [replace(c, score=s) for c, s in ranked]
            timings["rerank"] = (time.perf_counter() - t1) * 1000
        return RetrievalResult(
            chunks=fused[:top_k],
            acl_dropped=dense.acl_dropped + keyword.acl_dropped,
            dropped_chunk_ids=dense.dropped_chunk_ids + keyword.dropped_chunk_ids,
            timings_ms=timings,
            collapsed=collapsed,
            evidence_score=dense.evidence_score,
        )
