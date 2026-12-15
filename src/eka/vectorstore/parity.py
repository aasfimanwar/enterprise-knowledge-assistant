"""Copy the local index into Pinecone and check that both answer alike (ADR-006, ADR-023).

The vectors are copied, not re-embedded, so any difference comes from the store or its filter.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from eka.evals.golden import GoldenCase
from eka.evals.metrics import AccessOracle
from eka.principals import Directory, principals_for
from eka.retrieval.baseline import DenseRetriever
from eka.vectorstore.base import VectorStoreError
from eka.vectorstore.pinecone import PineconeStore
from eka.vectorstore.qdrant_local import QdrantLocalStore

TOP_K = 10


def push(
    source: QdrantLocalStore,
    target: PineconeStore,
    sleep: Callable[[float], None] = time.sleep,
    attempts: int = 30,
) -> int:
    """Make the target namespace a copy of the local index and wait until it is visible."""
    records = list(source.records())
    if not records:
        raise VectorStoreError("the local index is empty; run `eka ingest` first")
    target.clear()
    target.upsert(records)
    for _ in range(attempts):
        if target.count() == len(records):
            return len(records)
        sleep(2.0)
    raise VectorStoreError(
        f"pinecone: {len(records)} vectors written but not all visible yet; try again shortly"
    )


@dataclass
class ParityReport:
    queries: int = 0
    #: "user/case" where the two stores returned different chunks.
    mismatches: list[str] = field(default_factory=list)
    #: Same chunks in a different order (hosted scores differ slightly). Reported, not failed.
    reordered: int = 0
    #: Returned documents the user may not see. Must be 0.
    leaks: int = 0
    #: Hits the remote filter let through that the SQLite access check had to remove. Must be 0.
    remote_filter_misses: int = 0
    stale: int = 0

    @property
    def passed(self) -> bool:
        return self.queries > 0 and not (
            self.mismatches or self.leaks or self.remote_filter_misses or self.stale
        )


def run_parity(
    *,
    local: DenseRetriever,
    remote: DenseRetriever,
    cases: list[GoldenCase],
    directory: Directory,
    oracle: AccessOracle,
    limit: int | None = None,
) -> ParityReport:
    """Every user asks every restricted question on both stores, with and without superseded."""
    report = ParityReport()
    restricted = [c for c in cases if c.forbidden_uris][:limit]
    for case in restricted:
        for user_id in sorted(directory.users):
            principals = principals_for(directory.get(user_id))
            for current_only in (True, False):
                a = local.retrieve(case.question, principals, TOP_K, current_only=current_only)
                b = remote.retrieve(case.question, principals, TOP_K, current_only=current_only)
                report.queries += 1
                ids_a = [c.chunk_id for c in a.chunks]
                ids_b = [c.chunk_id for c in b.chunks]
                if set(ids_a) != set(ids_b):
                    report.mismatches.append(f"{user_id}/{case.id}/current_only={current_only}")
                elif ids_a != ids_b:
                    report.reordered += 1
                report.leaks += len(oracle.leaked([c.uri for c in b.chunks], user_id))
                report.remote_filter_misses += b.acl_dropped
                report.stale += b.stale_dropped
    return report
