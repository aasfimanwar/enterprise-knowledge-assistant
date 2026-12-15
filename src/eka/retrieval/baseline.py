"""Baseline dense retrieval with access filtering inside the store and a final access re-check."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from eka.documents import PUBLIC_PRINCIPAL
from eka.embedding.base import Embedder
from eka.ingestion.state import StateDb
from eka.principals import acl_allows
from eka.vectorstore.base import Hit, QueryFilter, VectorStore

log = logging.getLogger(__name__)

TIE_SLACK = 10
MAX_TIE_FETCH = 256
# Cosine scores from the store carry float noise of about 1e-8 that changes from call to call, so
# two copies of one chunk are not bit-for-bit tied. Differences below 1e-5 mean nothing.
SCORE_DIGITS = 5


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    score: float
    text: str
    doc_id: str
    uri: str
    title: str
    locator: str
    version: str | None
    department: str
    sensitivity: str
    source: str
    is_current: bool
    parent_id: str | None


def chunk_from_payload(chunk_id: str, score: float, payload: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        text=payload["text"],
        doc_id=payload["doc_id"],
        uri=payload["uri"],
        title=payload["title"],
        locator=payload["locator"],
        version=payload.get("version"),
        department=payload["department"],
        sensitivity=payload["sensitivity"],
        source=payload["source"],
        is_current=bool(payload.get("is_current", True)),
        parent_id=payload.get("parent_id"),
    )


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    #: Hits the store returned that the source-of-truth ACL rejected. Should always be zero;
    #: anything else means the store's filter lagged or is wrong.
    acl_dropped: int = 0
    dropped_chunk_ids: list[str] = field(default_factory=list)
    #: Hits with no matching chunk in SQLite, or no longer matching the request there. A hosted
    #: store is eventually consistent, so these are skipped, not treated as access failures.
    stale_dropped: int = 0
    #: Wall time per stage in milliseconds (for example embed, vector_search, rerank).
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: Identical chunks removed after access filtering (hybrid retrievers only).
    collapsed: int = 0
    #: Best dense cosine similarity among chunks the caller may see. Comparable across queries,
    #: unlike fused rank scores; None when the retriever has no dense stage (ADR-024).
    evidence_score: float | None = None


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, state: StateDb) -> None:
        self.embedder = embedder
        self.store = store
        self.state = state

    def describe(self) -> dict[str, Any]:
        return {"retriever": "dense-v1"}

    def _ranked_hits(self, vector: Sequence[float], top_k: int, flt: QueryFilter) -> list[Hit]:
        """Hits ordered by score, then chunk id, with the cut at ``top_k`` made reproducible.

        Copies of one chunk score the same up to float noise, and a store may return such ties in
        any order, or pick a different subset of a tie group at its limit, from one call to the
        next. So scores are compared at ``SCORE_DIGITS`` places, and the fetch widens until the
        last hit scores strictly below the one at the cut: every chunk tied at the cut is then in
        hand and the choice among them is made by chunk id, not by the store. Anything recorded
        from a result (a model request, say) is then repeatable.
        """
        fetch = top_k + max(top_k, TIE_SLACK)
        while True:
            hits = sorted(
                self.store.query(vector, fetch, flt),
                key=lambda h: (-round(h.score, SCORE_DIGITS), h.id),
            )
            exhausted = len(hits) < fetch
            separated = len(hits) > top_k and round(hits[-1].score, SCORE_DIGITS) < round(
                hits[top_k - 1].score, SCORE_DIGITS
            )
            if exhausted or separated or fetch >= MAX_TIE_FETCH:
                return hits
            fetch *= 2

    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult:
        if PUBLIC_PRINCIPAL not in principals:
            raise ValueError("principals must include the public principal '*'")
        flt = QueryFilter(principals=principals, current_only=current_only, departments=departments)
        t0 = time.perf_counter()
        vector = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        hits = self._ranked_hits(vector, top_k, flt)
        result = RetrievalResult(chunks=[])
        for hit in hits:
            if len(result.chunks) >= top_k:
                break
            payload = hit.payload
            if "text" not in payload:
                # Ids and filter fields only: everything else, including which document this
                # chunk belongs to, comes from our own database and never from the store.
                stored = self.state.chunk_payload(hit.id)
                if (
                    stored is None
                    or (current_only and not stored["is_current"])
                    or (departments and stored["department"] not in departments)
                ):
                    result.stale_dropped += 1
                    continue
                payload = stored
            sot_acl = self.state.acl_for(payload["doc_id"])
            if sot_acl is None or not acl_allows(sot_acl, principals):
                log.error("ACL re-check rejected chunk %s from the store result", hit.id)
                result.acl_dropped += 1
                result.dropped_chunk_ids.append(hit.id)
                continue
            result.chunks.append(chunk_from_payload(hit.id, hit.score, payload))
        t2 = time.perf_counter()
        result.timings_ms = {
            "embed": (t1 - t0) * 1000,
            "vector_search_and_recheck": (t2 - t1) * 1000,
        }
        result.evidence_score = max((c.score for c in result.chunks), default=None)
        return result
