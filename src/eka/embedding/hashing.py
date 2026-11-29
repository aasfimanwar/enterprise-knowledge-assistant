"""Deterministic bag-of-words hashing embedder.

For offline runs and unit tests only. It captures word overlap, not meaning, so it is marked
``reportable = False``: the evaluation harness (Phase 2) refuses to log results produced with it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9£%]+")


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self._dim = dim

    @property
    def model_name(self) -> str:
        return f"hashing-bow-{self._dim}"

    @property
    def runtime(self) -> str:
        return "eka-hashing 1"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def reportable(self) -> bool:
        return False

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
