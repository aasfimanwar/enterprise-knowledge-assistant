"""Embedder contract. Queries and documents must come from the same model (see the index guard)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def runtime(self) -> str:
        """Library and version that produced the vectors, recorded in index metadata."""
        ...

    @property
    def dim(self) -> int: ...

    @property
    def reportable(self) -> bool:
        """False for stand-ins that must never produce numbers in RESULTS.md."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...
