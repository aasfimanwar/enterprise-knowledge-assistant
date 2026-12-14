"""Calibrate the evidence-score threshold below which the service refuses without a model call.

Cosine similarity of the best retrieved chunk is compared across answerable questions and
questions that should be refused. The threshold is the largest value that keeps over-refusal on
answerable dev cases at or below the target; the cost of that choice (how many should-refuse cases
still get through) is reported with intervals, never hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from eka.evals.golden import GoldenCase
from eka.evals.stats import bootstrap_ci
from eka.generation.threshold import RefusalThreshold

DEFAULT_TARGET = 0.05
REFUSE_STRATA = ("unanswerable", "adversarial", "access_denied")


@dataclass(frozen=True)
class Choice:
    threshold: float
    over_refusal: float
    correct_refusal: float | None


def choose_threshold(
    answerable: list[float], refuse: list[float], max_over_refusal: float = DEFAULT_TARGET
) -> Choice:
    """The largest threshold whose over-refusal on ``answerable`` is at most the target."""
    if not answerable:
        raise ValueError("no answerable cases with an evidence score")
    ordered = sorted(answerable)
    allowed = math.floor(max_over_refusal * len(ordered) + 1e-9)
    threshold = ordered[min(allowed, len(ordered) - 1)]
    over = sum(1 for s in ordered if s < threshold) / len(ordered)
    correct = (sum(1 for s in refuse if s < threshold) / len(refuse)) if refuse else None
    return Choice(threshold, over, correct)


def calibrate(
    run: dict[str, Any],
    golden: dict[str, GoldenCase],
    max_over_refusal: float = DEFAULT_TARGET,
) -> RefusalThreshold:
    if not run["reportable"]:
        raise ValueError(
            "a stand-in embedder's scores are meaningless; calibrate a LITE or FULL run"
        )
    if run["golden"]["split"] != "dev":
        raise ValueError("calibrate on the dev split; the test split stays locked")
    answerable: list[tuple[str, float]] = []
    refuse: list[tuple[str, float]] = []
    for case in run["cases"]:
        score = case.get("evidence_score")
        gold = golden.get(case["id"])
        if score is None or gold is None:
            continue
        if gold.expected_behavior == "refuse":
            refuse.append((gold.stratum, score))
        else:
            answerable.append((gold.stratum, score))
    if not answerable:
        raise ValueError(
            "this run has no evidence scores; re-run `eka eval retrieval` with a dense or hybrid "
            "retriever (runs made before Phase 4 did not record them)"
        )
    choice = choose_threshold([s for _, s in answerable], [s for _, s in refuse], max_over_refusal)
    over = bootstrap_ci([1.0 if s < choice.threshold else 0.0 for _, s in answerable], seed=1)
    correct = bootstrap_ci([1.0 if s < choice.threshold else 0.0 for _, s in refuse], seed=2)
    by_stratum: dict[str, Any] = {}
    for label, rows in (("answerable", answerable), ("refuse", refuse)):
        for stratum in sorted({st for st, _ in rows}):
            scores = [s for st, s in rows if st == stratum]
            refused = sum(1 for s in scores if s < choice.threshold)
            by_stratum[stratum] = {
                "kind": label,
                "cases": len(scores),
                "refused_before_model": refused,
                "mean_score": sum(scores) / len(scores),
            }
    return RefusalThreshold(
        threshold=choice.threshold,
        profile=run["profile"],
        embedder_model=run["system"]["embedder"],
        embedding_dim=run["system"]["embedding_dim"],
        retriever=run["system"].get("retriever", "unknown"),
        golden_version=run["golden"]["version"],
        from_run=run["run_id"],
        git_sha=run["git_sha"],
        over_refusal_target=max_over_refusal,
        n_answerable=len(answerable),
        n_refuse=len(refuse),
        over_refusal=over.as_dict(),
        correct_refusal=correct.as_dict(),
        by_stratum=by_stratum,
    )
