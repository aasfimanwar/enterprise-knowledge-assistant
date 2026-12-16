"""The semantic cache: when it may reuse an answer and, more importantly, when it may not."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eka.cache.calibrate import calibrate
from eka.cache.semantic import (
    CacheThreshold,
    MemoryBackend,
    RedisBackend,
    SemanticCache,
    anchors,
    load_cache_threshold,
    scope_key,
)
from eka.embedding.hashing import HashingEmbedder
from eka.evals.golden import load_golden

GOLDEN = Path(__file__).resolve().parents[2] / "evals" / "golden_v2.jsonl"


class Flat(HashingEmbedder):
    """Every question looks identical, so only the guards can keep answers apart."""

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def cache(threshold: float | None = 0.9, **kw: Any) -> SemanticCache:
    return SemanticCache(MemoryBackend(), Flat(), threshold=threshold, **kw)


def test_the_same_question_hits_whatever_its_case_and_spacing() -> None:
    c = cache(threshold=None)
    c.store("How much leave?", "s", {"answer": "a"})
    assert c.lookup("how  much LEAVE", "s") == ({"answer": "a"}, "exact")


def test_without_a_calibrated_threshold_a_rewording_misses() -> None:
    c = cache(threshold=None)
    c.store("How much leave?", "s", {"answer": "a"})
    assert c.lookup("how much holiday", "s") is None


def test_a_rewording_hits_above_the_threshold_only_within_its_scope() -> None:
    c = cache()
    c.store("how much leave", "s", {"answer": "a"})
    assert c.lookup("how much holiday", "s") == ({"answer": "a"}, "semantic")
    assert c.lookup("how much holiday", "another scope") is None


def test_different_names_or_numbers_never_share_an_answer() -> None:
    c = cache()
    c.store("What is the leave allowance in the UK?", "s", {"answer": "29"})
    assert c.lookup("What is the leave allowance in the US?", "s") is None
    assert c.lookup("What is the leave allowance?", "s") is None
    c.store("What was the hotel cap in 2024?", "s", {"answer": "x"})
    assert c.lookup("What was the hotel cap in 2025?", "s") is None
    assert anchors("Can I work from Spain?") == {"spain"}


def test_scopes_differ_with_principals_and_index_version() -> None:
    base = {"principals": ["*"], "index": "1"}
    assert scope_key(**base) != scope_key(principals=["*", "group:hr"], index="1")
    assert scope_key(**base) != scope_key(principals=["*"], index="2")


def test_entries_expire_and_the_oldest_are_dropped() -> None:
    expired = cache(ttl_s=0)
    expired.store("q", "s", {})
    assert expired.lookup("q", "s") is None
    small = cache(threshold=None, max_entries=2)
    for q in ("one", "two", "three"):
        small.store(q, "s", {"q": q})
    assert small.lookup("one", "s") is None
    assert small.lookup("three", "s") is not None


class BrokenRedis:
    def __getattr__(self, name: str) -> Any:
        raise ConnectionError("redis is down")


def test_an_unreachable_cache_is_a_miss_not_an_error() -> None:
    c = SemanticCache(RedisBackend(BrokenRedis()), Flat(), threshold=0.9)
    c.store("q", "s", {})
    assert c.lookup("q", "s") is None


class DictRedis:
    def __init__(self) -> None:
        self.data: dict[str, dict[str, str]] = {}
        self.ttl: dict[str, int] = {}

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.data.get(name, {}))

    def hset(self, name: str, key: str, value: str) -> None:
        self.data.setdefault(name, {})[key] = value

    def expire(self, name: str, seconds: int) -> None:
        self.ttl[name] = seconds

    def hdel(self, name: str, *keys: str) -> None:
        for key in keys:
            self.data[name].pop(key, None)


def test_the_redis_backend_stores_with_an_expiry() -> None:
    client = DictRedis()
    c = SemanticCache(RedisBackend(client), Flat(), ttl_s=60, max_entries=1)
    c.store("first", "s", {"n": 1})
    c.store("second", "s", {"n": 2})
    assert client.ttl["s"] == 60
    assert len(client.data["s"]) == 1
    assert c.lookup("second", "s") == ({"n": 2}, "exact")


def test_calibration_allows_no_wrong_pair_on_dev() -> None:
    embedder = HashingEmbedder()
    found = calibrate(load_golden(GOLDEN), embedder, "v")
    assert found.threshold > found.max_negative
    assert found.negative_pairs > 100
    assert 0 <= found.paraphrase_hits <= found.paraphrase_pairs


def test_a_threshold_for_another_embedder_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    embedder = HashingEmbedder()
    found = calibrate(load_golden(GOLDEN), embedder, "v")
    path.write_text(found.model_dump_json(), encoding="utf-8")
    assert load_cache_threshold(path, embedder) == found.threshold
    other = CacheThreshold(**{**found.model_dump(), "embedder_model": "other"})
    path.write_text(other.model_dump_json(), encoding="utf-8")
    assert load_cache_threshold(path, embedder) is None
    assert load_cache_threshold(tmp_path / "missing.json", embedder) is None
