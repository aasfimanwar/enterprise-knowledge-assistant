"""Local ONNX embeddings through fastembed (no PyTorch). Models download on first use."""

from __future__ import annotations

import importlib.metadata
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

KNOWN_DIMS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
}


class FastEmbedEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | None = None,
        batch_size: int = 32,
        threads: int | None = None,
        query_instruction: str = "",
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._threads = threads
        self._query_instruction = query_instruction
        self._model: Any = None
        self._dim = KNOWN_DIMS.get(model_name)

    def _load(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding  # imported lazily: heavy, optional extra

            kwargs: dict[str, Any] = {"model_name": self._model_name}
            if self._cache_dir is not None:
                kwargs["cache_dir"] = str(self._cache_dir)
            if self._threads is not None:
                kwargs["threads"] = self._threads
            self._model = TextEmbedding(**kwargs)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def runtime(self) -> str:
        return f"fastembed {importlib.metadata.version('fastembed')}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("dimension probe"))
        return self._dim

    @property
    def reportable(self) -> bool:
        return True

    @staticmethod
    def _unit(vector: Any) -> list[float]:
        values = [float(x) for x in vector]
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values] if norm else values

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        return [self._unit(v) for v in model.embed(list(texts), batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        vector = next(iter(model.embed([f"{self._query_instruction}{text}"])))
        return self._unit(vector)
