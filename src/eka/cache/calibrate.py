"""Pick the similarity threshold from the golden set: no wrong reuse first, hit rate second."""

from __future__ import annotations

from itertools import combinations

from eka.cache.semantic import CacheThreshold, anchors, cosine, normalise
from eka.embedding.base import Embedder
from eka.evals.golden import GoldenCase

MARGIN = 0.005


def calibrate(cases: list[GoldenCase], embedder: Embedder, version: str) -> CacheThreshold:
    """On the dev split only. A paraphrase and its source should share an answer; questions about
    different facts must not. The threshold sits just above the closest such wrong pair."""
    dev = [c for c in cases if c.split == "dev"]
    vectors = {c.id: embedder.embed_query(c.question) for c in dev}

    def group(case: GoldenCase) -> str:
        return case.paraphrase_of or case.id

    negatives: list[float] = []
    for a, b in combinations(dev, 2):
        if group(a) == group(b) or (a.fact_id and a.fact_id == b.fact_id):
            continue
        if normalise(a.question) == normalise(b.question):
            continue  # the same text is an exact hit, which is right by construction
        if anchors(a.question) == anchors(b.question):  # other pairs can never hit
            negatives.append(cosine(vectors[a.id], vectors[b.id]))
    by_id = {c.id: c for c in dev}
    positives = [(c, by_id[c.paraphrase_of]) for c in dev if c.paraphrase_of in by_id]
    if not negatives or not positives:
        raise ValueError("the golden set needs paraphrases and unrelated questions")
    threshold = min(max(negatives) + MARGIN, 1.0)
    hits = sum(
        anchors(a.question) == anchors(b.question)
        and cosine(vectors[a.id], vectors[b.id]) >= threshold
        for a, b in positives
    )
    return CacheThreshold(
        threshold=threshold,
        embedder_model=embedder.model_name,
        embedding_dim=embedder.dim,
        golden_version=version,
        max_negative=max(negatives),
        negative_pairs=len(negatives),
        paraphrase_pairs=len(positives),
        paraphrase_hits=hits,
    )
