"""Local vector store on Qdrant's embedded mode (in memory or on disk).

Used for CI, fast evals and offline work. Qdrant documents local mode as suited to development,
prototyping and testing; Pinecone is the store of record for demos (Phase 4). Search is exact and
the whole collection is held in memory, which is fine at this corpus size.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path

from qdrant_client import QdrantClient, models

from eka.vectorstore.base import Hit, IndexSpec, QueryFilter, VectorRecord

COLLECTION = "chunks"
META_FILE = "eka_index.json"


def _point_id(chunk_id: str) -> str:
    return str(uuid.UUID(hex=chunk_id))


class QdrantLocalStore:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        if path is not None:
            path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(path))
        else:
            self._client = QdrantClient(":memory:")
        self._memory_meta: IndexSpec | None = None

    # ---- index metadata -------------------------------------------------------------

    def _read_meta(self) -> IndexSpec | None:
        if self._path is None:
            return self._memory_meta
        meta = self._path / META_FILE
        if not meta.exists():
            return None
        return IndexSpec(**json.loads(meta.read_text(encoding="utf-8")))

    def _write_meta(self, spec: IndexSpec) -> None:
        if self._path is None:
            self._memory_meta = spec
            return
        data = {
            "embedder_model": spec.embedder_model,
            "embedder_runtime": spec.embedder_runtime,
            "dim": spec.dim,
            "metric": spec.metric,
        }
        (self._path / META_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def ensure_index(self, spec: IndexSpec) -> None:
        existing = self._read_meta()
        if existing is not None:
            spec.check_compatible(existing)
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=spec.dim, distance=models.Distance.COSINE),
            )
        if existing is None:
            self._write_meta(spec)

    # ---- writes ---------------------------------------------------------------------

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=_point_id(r.id),
                    vector=r.vector,
                    payload={**r.payload, "chunk_id": r.id},
                )
                for r in records
            ],
        )

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._client.delete(
                COLLECTION,
                points_selector=models.PointIdsList(points=[_point_id(i) for i in ids]),
            )

    def set_current(self, ids: Sequence[str], is_current: bool, superseded_by: str | None) -> None:
        if ids:
            self._client.set_payload(
                COLLECTION,
                payload={"is_current": is_current, "superseded_by": superseded_by},
                points=[_point_id(i) for i in ids],
            )

    # ---- reads ----------------------------------------------------------------------

    @staticmethod
    def _filter(flt: QueryFilter) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(
                key="acl_principals", match=models.MatchAny(any=sorted(flt.principals))
            )
        ]
        if flt.current_only:
            must.append(
                models.FieldCondition(key="is_current", match=models.MatchValue(value=True))
            )
        if flt.departments:
            must.append(
                models.FieldCondition(
                    key="department", match=models.MatchAny(any=list(flt.departments))
                )
            )
        return models.Filter(must=must)

    def query(self, vector: Sequence[float], top_k: int, flt: QueryFilter) -> list[Hit]:
        result = self._client.query_points(
            COLLECTION,
            query=list(vector),
            limit=top_k,
            query_filter=self._filter(flt),
            with_payload=True,
        )
        return [
            Hit(
                id=str((p.payload or {}).get("chunk_id", p.id)),
                score=p.score,
                payload=p.payload or {},
            )
            for p in result.points
        ]

    def records(self, batch: int = 256) -> Iterator[VectorRecord]:
        """Every stored vector with its payload, for copying into another store."""
        if not self._client.collection_exists(COLLECTION):
            return
        offset = None
        while True:
            points, offset = self._client.scroll(
                COLLECTION, limit=batch, offset=offset, with_payload=True, with_vectors=True
            )
            for p in points:
                payload = p.payload or {}
                yield VectorRecord(id=str(payload["chunk_id"]), vector=p.vector, payload=payload)
            if offset is None:
                return

    def count(self) -> int:
        if not self._client.collection_exists(COLLECTION):
            return 0
        return int(self._client.count(COLLECTION, exact=True).count)

    def close(self) -> None:
        self._client.close()
