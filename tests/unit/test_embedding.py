from __future__ import annotations

import math
import os

import pytest

from eka.embedding.hashing import HashingEmbedder


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(128)
    v1, v2 = e.embed_query("annual leave policy"), e.embed_documents(["annual leave policy"])[0]
    assert v1 == v2
    assert len(v1) == e.dim == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_hashing_embedder_ranks_word_overlap_higher() -> None:
    e = HashingEmbedder()
    query = e.embed_query("how many days of annual leave")
    close, far = e.embed_documents(
        ["annual leave days entitlement", "vpn client session timeout hours"]
    )
    assert cosine(query, close) > cosine(query, far)


def test_hashing_embedder_is_never_reportable() -> None:
    e = HashingEmbedder()
    assert e.reportable is False
    assert e.model_name == "hashing-bow-256"
    assert HashingEmbedder(64).model_name != e.model_name


def test_empty_text_gives_a_zero_vector_not_an_error() -> None:
    assert set(HashingEmbedder(32).embed_query("")) == {0.0}


def test_too_small_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="dim"):
        HashingEmbedder(8)


@pytest.mark.model
@pytest.mark.skipif(
    os.environ.get("EKA_RUN_MODEL_TESTS") != "1", reason="set EKA_RUN_MODEL_TESTS=1"
)
def test_bge_small_end_to_end(tmp_path: object) -> None:
    from pathlib import Path

    from eka.embedding.fastembed_embedder import FastEmbedEmbedder

    e = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache_dir=Path(str(tmp_path)) / "models")
    assert e.dim == 384
    assert e.reportable is True
    docs = e.embed_documents(
        [
            "Employees receive 27 days of paid annual leave.",
            "The VPN session times out after 8 hours.",
        ]
    )
    query = e.embed_query("How much holiday do I get?")
    assert len(query) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in query)), 1.0, rel_tol=1e-4)
    assert cosine(query, docs[0]) > cosine(query, docs[1])
