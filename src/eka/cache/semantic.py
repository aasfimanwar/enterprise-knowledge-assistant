"""Reuse an answer for a repeated or closely reworded question (ADR-025).

Safety rules, in order of importance:
- Entries live in a *scope*: the caller's exact principals, the index version and everything else
  that shapes an answer. People with different access never share an entry, and any document or
  permission change starts a new scope.
- Without a calibrated threshold only the same question (ignoring case and spacing) hits.
- A reworded question never hits when the two differ in numbers or names ("UK" against "US").
- A cache failure is a miss. It never blocks a request and never widens what is returned.

Vectors are compared in Python: a scope holds at most a few hundred entries.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eka.config import Settings
from eka.embedding.base import Embedder

log = logging.getLogger(__name__)

_WORD = re.compile(r"[A-Za-z0-9]+")


class CacheThreshold(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold: float
    embedder_model: str
    embedding_dim: int
    golden_version: str
    max_negative: float
    negative_pairs: int
    paraphrase_pairs: int
    paraphrase_hits: int


def normalise(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?.! ")


def anchors(question: str) -> frozenset[str]:
    """Numbers, acronyms and capitalised names. Embeddings blur these; answers depend on them."""
    words = _WORD.findall(question)
    found = {
        w.lower()
        for i, w in enumerate(words)
        if any(ch.isdigit() for ch in w) or (w[0].isupper() and (i > 0 or w[1:2].isupper()))
    }
    # "I" says nothing about the subject.
    return frozenset(found - {"i"})


def scope_key(**parts: Any) -> str:
    canonical = json.dumps(parts, sort_keys=True)
    return "eka:cache:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


class Backend(Protocol):
    def entries(self, scope: str) -> dict[str, str]: ...

    def put(self, scope: str, key: str, value: str, ttl_s: int) -> None: ...

    def remove(self, scope: str, keys: Sequence[str]) -> None: ...


class MemoryBackend:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, str]] = {}

    def entries(self, scope: str) -> dict[str, str]:
        return dict(self._data.get(scope, {}))

    def put(self, scope: str, key: str, value: str, ttl_s: int) -> None:
        self._data.setdefault(scope, {})[key] = value

    def remove(self, scope: str, keys: Sequence[str]) -> None:
        for key in keys:
            self._data.get(scope, {}).pop(key, None)


class RedisBackend:
    """One Redis hash per scope, expiring as a whole some time after its last write."""

    def __init__(self, client: Any) -> None:
        self._client = client

    @classmethod
    def from_url(cls, url: str) -> RedisBackend:
        import redis

        return cls(
            redis.Redis.from_url(
                url, decode_responses=True, socket_timeout=0.5, socket_connect_timeout=0.5
            )
        )

    def entries(self, scope: str) -> dict[str, str]:
        return dict(self._client.hgetall(scope))

    def put(self, scope: str, key: str, value: str, ttl_s: int) -> None:
        self._client.hset(scope, key, value)
        self._client.expire(scope, ttl_s)

    def remove(self, scope: str, keys: Sequence[str]) -> None:
        if keys:
            self._client.hdel(scope, *keys)


class SemanticCache:
    def __init__(
        self,
        backend: Backend,
        embedder: Embedder,
        threshold: float | None = None,
        ttl_s: int = 3600,
        max_entries: int = 200,
    ) -> None:
        self.backend = backend
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries

    @staticmethod
    def _key(question: str) -> str:
        return hashlib.sha256(normalise(question).encode("utf-8")).hexdigest()

    def _live(self, scope: str) -> dict[str, dict[str, Any]]:
        now = time.time()
        rows = {k: json.loads(v) for k, v in self.backend.entries(scope).items()}
        return {k: row for k, row in rows.items() if now - row["at"] < self.ttl_s}

    def lookup(self, question: str, scope: str) -> tuple[dict[str, Any], str] | None:
        try:
            rows = self._live(scope)
            if not rows:
                return None
            exact = rows.get(self._key(question))
            if exact is not None:
                return exact["response"], "exact"
            if self.threshold is None:
                return None
            wanted = anchors(question)
            candidates = [r for r in rows.values() if frozenset(r["anchors"]) == wanted]
            if not candidates:
                return None
            vector = self.embedder.embed_query(question)
            score, best = max(
                ((cosine(vector, r["vector"]), r) for r in candidates), key=lambda p: p[0]
            )
            return (best["response"], "semantic") if score >= self.threshold else None
        except Exception:  # an unreachable or corrupt cache must not fail the request
            log.warning("cache lookup failed", exc_info=True)
            return None

    def store(self, question: str, scope: str, response: dict[str, Any]) -> None:
        try:
            row = {
                "at": time.time(),
                "anchors": sorted(anchors(question)),
                "vector": self.embedder.embed_query(question),
                "response": response,
            }
            existing = self.backend.entries(scope)
            overflow = len(existing) - self.max_entries + 1
            if overflow > 0:
                oldest = sorted(existing, key=lambda k: json.loads(existing[k])["at"])
                self.backend.remove(scope, oldest[:overflow])
            self.backend.put(scope, self._key(question), json.dumps(row), self.ttl_s)
        except Exception:
            log.warning("cache store failed", exc_info=True)


def load_cache_threshold(path: Path, embedder: Embedder) -> float | None:
    """The calibrated threshold, or None (exact matches only) if there is none for this model."""
    try:
        found = CacheThreshold.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if found.embedder_model != embedder.model_name or found.embedding_dim != embedder.dim:
        log.warning("cache threshold is for another embedder; using exact matches only")
        return None
    return found.threshold


def build_cache(settings: Settings, embedder: Embedder) -> SemanticCache:
    backend: Backend = (
        RedisBackend.from_url(settings.redis_url) if settings.cache == "redis" else MemoryBackend()
    )
    return SemanticCache(
        backend,
        embedder,
        threshold=load_cache_threshold(settings.cache_threshold_path, embedder),
        ttl_s=settings.cache_ttl_s,
        max_entries=settings.cache_max_entries,
    )
