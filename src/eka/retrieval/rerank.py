"""Cross-encoder rerankers. fastembed runs them on ONNX Runtime, like the embedder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage, in the same order. Higher is more relevant."""
        ...


class FastEmbedReranker:
    """``Xenova/ms-marco-MiniLM-L-6-v2`` (LITE) or ``BAAI/bge-reranker-base`` (FULL)."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model_name = model_name
        self._model: Any = TextCrossEncoder(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(passages))]


class FunctionReranker:
    """Wraps a plain function; used by tests so no model download is needed."""

    def __init__(self, fn: Callable[[str, str], float], name: str = "function-reranker") -> None:
        self._fn = fn
        self._name = name

    @property
    def model_name(self) -> str:
        return self._name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [self._fn(query, p) for p in passages]
