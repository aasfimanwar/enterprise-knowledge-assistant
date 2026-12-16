"""The Redis backend against a real redis-server (skipped where none is installed)."""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from eka.cache.semantic import RedisBackend, SemanticCache
from eka.embedding.hashing import HashingEmbedder

pytestmark = pytest.mark.skipif(
    shutil.which("redis-server") is None, reason="redis-server is not installed"
)


@pytest.fixture
def url(tmp_path: Path) -> Iterator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(  # noqa: S603
        ["redis-server", "--port", str(port), "--save", "", "--dir", str(tmp_path)],  # noqa: S607
        stdout=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.1).close()
                break
            except OSError:
                time.sleep(0.1)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        proc.wait(5)


def test_entries_round_trip_expire_and_stay_in_their_scope(url: str) -> None:
    cache = SemanticCache(RedisBackend.from_url(url), HashingEmbedder(), ttl_s=1, max_entries=2)
    cache.store("how much leave", "eka:cache:a", {"answer": "29"})
    assert cache.lookup("How much leave?", "eka:cache:a") == ({"answer": "29"}, "exact")
    assert cache.lookup("how much leave", "eka:cache:b") is None
    time.sleep(1.2)
    assert cache.lookup("how much leave", "eka:cache:a") is None


def test_an_unreachable_redis_is_a_miss() -> None:
    cache = SemanticCache(RedisBackend.from_url("redis://127.0.0.1:1/0"), HashingEmbedder())
    cache.store("q", "s", {})
    assert cache.lookup("q", "s") is None
