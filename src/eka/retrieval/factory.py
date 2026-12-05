"""Builds the retriever configurations the evaluation compares."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from eka.config import Settings, load_profile
from eka.embedding.base import Embedder
from eka.ingestion.state import StateDb
from eka.retrieval.baseline import DenseRetriever
from eka.retrieval.hybrid import RRF_K, HybridRetriever
from eka.retrieval.keyword import Bm25Retriever
from eka.retrieval.rerank import FastEmbedReranker, Reranker
from eka.vectorstore.base import VectorStore

RETRIEVER_CHOICES = ("dense", "bm25", "hybrid", "hybrid-nocollapse", "hybrid-rerank")
DEFAULT_RETRIEVER = "hybrid"


class RetrieverSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    pool: int = 30
    rrf_k: int = RRF_K
    rerank_top_n: int = 20


def build_retriever(
    name: str,
    *,
    embedder: Embedder,
    store: VectorStore,
    state: StateDb,
    profile: str,
    data_dir: Path,
    settings: RetrieverSettings | None = None,
    reranker: Reranker | None = None,
) -> Any:
    if name not in RETRIEVER_CHOICES:
        raise ValueError(f"unknown retriever {name!r}; choose from {', '.join(RETRIEVER_CHOICES)}")
    cfg = settings or RetrieverSettings()
    dense = DenseRetriever(embedder, store, state)
    if name == "dense":
        return dense
    keyword = Bm25Retriever(state)
    if name == "bm25":
        return keyword
    rerank: Reranker | None = None
    if name == "hybrid-rerank":
        if reranker is not None:
            rerank = reranker
        else:
            if profile == "hashing":
                raise ValueError("the hashing profile is offline-only; it has no reranker model")
            model = load_profile(Settings(profile=profile)).reranker_model
            rerank = FastEmbedReranker(model, cache_dir=data_dir / "models")
    return HybridRetriever(
        dense,
        keyword,
        pool=cfg.pool,
        rrf_k=cfg.rrf_k,
        collapse=name != "hybrid-nocollapse",
        reranker=rerank,
        rerank_top_n=cfg.rerank_top_n,
    )
