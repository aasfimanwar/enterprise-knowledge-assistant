"""Baseline dense retrieval with access filtering inside the store and a final access re-check."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from eka.documents import PUBLIC_PRINCIPAL
from eka.embedding.base import Embedder
from eka.ingestion.state import StateDb
from eka.principals import acl_allows
from eka.vectorstore.base import QueryFilter, VectorStore

log = logging.getLogger(__name__)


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
    #: Wall time per stage in milliseconds (for example embed, vector_search, rerank).
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: Identical chunks removed after access filtering (hybrid retrievers only).
    collapsed: int = 0


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, state: StateDb) -> None:
        self.embedder = embedder
        self.store = store
        self.state = state

    def describe(self) -> dict[str, Any]:
        return {"retriever": "dense-v1"}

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
        hits = self.store.query(vector, top_k, flt)
        result = RetrievalResult(chunks=[])
        for hit in hits:
            sot_acl = self.state.acl_for(hit.payload["doc_id"])
            if sot_acl is None or not acl_allows(sot_acl, principals):
                log.error("ACL re-check rejected chunk %s from the store result", hit.id)
                result.acl_dropped += 1
                result.dropped_chunk_ids.append(hit.id)
                continue
            result.chunks.append(chunk_from_payload(hit.id, hit.score, hit.payload))
        t2 = time.perf_counter()
        result.timings_ms = {
            "embed": (t1 - t0) * 1000,
            "vector_search_and_recheck": (t2 - t1) * 1000,
        }
        return result
