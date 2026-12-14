"""The calibrated refusal threshold and the check that it still matches the system (ADR-024)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

THRESHOLD_PATH = Path("evals/refusal_threshold.json")


class ThresholdError(Exception):
    """The refusal threshold is missing or was calibrated for something else."""


class RefusalThreshold(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold: float
    profile: str
    embedder_model: str
    embedding_dim: int
    retriever: str
    golden_version: str
    from_run: str
    git_sha: str
    over_refusal_target: float
    n_answerable: int
    n_refuse: int
    over_refusal: dict[str, Any]
    correct_refusal: dict[str, Any]
    by_stratum: dict[str, Any]


def load_threshold(
    path: Path = THRESHOLD_PATH, *, embedder_model: str, embedding_dim: int
) -> RefusalThreshold:
    """Read the threshold, failing unless it was calibrated for this embedder."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ThresholdError(
            f"no refusal threshold at {path}; run `eka eval calibrate-refusal` on a LITE run"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ThresholdError(f"{path} is not valid JSON") from exc
    threshold = RefusalThreshold.model_validate(data)
    if (threshold.embedder_model, threshold.embedding_dim) != (embedder_model, embedding_dim):
        raise ThresholdError(
            f"the refusal threshold was calibrated for {threshold.embedder_model} "
            f"({threshold.embedding_dim}), not {embedder_model} ({embedding_dim}); recalibrate"
        )
    return threshold
