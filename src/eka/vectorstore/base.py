"""VectorStore contract used by the local adapter now and the Pinecone adapter in Phase 4."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class VectorStoreError(Exception):
    """The store could not do what was asked. Callers fail closed: no partial results."""


class EmbedderMismatchError(Exception):
    """The index was built with a different embedder than the one now querying or writing it."""


@dataclass(frozen=True)
class IndexSpec:
    """What an index was built with. Model name and dimension must match to use the index."""

    embedder_model: str
    embedder_runtime: str
    dim: int
    metric: str = "cosine"

    def check_compatible(self, existing: IndexSpec) -> None:
        if existing.embedder_model != self.embedder_model or existing.dim != self.dim:
            raise EmbedderMismatchError(
                f"index was built with {existing.embedder_model!r} (dim {existing.dim}) but the "
                f"current embedder is {self.embedder_model!r} (dim {self.dim}); "
                "build a separate index for each embedder"
            )


class VectorRecord(BaseModel):
    id: str
    vector: list[float]
    payload: dict[str, Any]


class Hit(BaseModel):
    id: str
    score: float
    payload: dict[str, Any]


class QueryFilter(BaseModel):
    """Access and scope filter applied inside the store, never in the prompt."""

    model_config = ConfigDict(frozen=True)

    principals: frozenset[str]
    current_only: bool = True
    departments: tuple[str, ...] | None = None


class VectorStore(Protocol):
    def ensure_index(self, spec: IndexSpec) -> None:
        """Create the index, or verify it matches ``spec``. Raises ``EmbedderMismatchError``."""
        ...

    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    def delete(self, ids: Sequence[str]) -> None: ...

    def set_current(
        self, ids: Sequence[str], is_current: bool, superseded_by: str | None
    ) -> None: ...

    def query(self, vector: Sequence[float], top_k: int, flt: QueryFilter) -> list[Hit]: ...

    def count(self) -> int: ...

    def close(self) -> None: ...
