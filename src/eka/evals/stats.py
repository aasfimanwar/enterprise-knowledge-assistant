"""Small statistics helpers: bootstrap intervals, paired comparisons, percentiles, kappa.

Pure Python on purpose: the evaluation sets are a few hundred cases at most, and the same code
must run in the slim CI image without numpy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

N_BOOT = 2000
ALPHA = 0.05


@dataclass(frozen=True)
class Interval:
    """A mean with a 95% percentile-bootstrap interval. ``mean`` is None when there is no data."""

    mean: float | None
    lo: float | None
    hi: float | None
    n: int

    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)

    def fmt(self, digits: int = 3) -> str:
        if self.mean is None or self.lo is None or self.hi is None:
            return "n/a (no cases)"
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}] n={self.n}"


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q / 100
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = N_BOOT, seed: int = 0, alpha: float = ALPHA
) -> Interval:
    n = len(values)
    if n == 0:
        return Interval(None, None, None, 0)
    mean = sum(values) / n
    if n == 1 or len(set(values)) == 1:
        return Interval(mean, mean, mean, n)
    rng = random.Random(seed)  # noqa: S311  seeded resampling, not security
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    lo = percentile(means, 100 * alpha / 2)
    hi = percentile(means, 100 * (1 - alpha / 2))
    return Interval(mean, lo, hi, n)


Verdict = Literal["improved", "regressed", "no claim"]


@dataclass(frozen=True)
class PairedResult:
    """Difference ``b - a`` over the same cases. A claim needs an interval that excludes zero."""

    diff: Interval
    verdict: Verdict
    higher_is_better: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "diff": self.diff.as_dict(),
            "verdict": self.verdict,
            "higher_is_better": self.higher_is_better,
        }


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> PairedResult:
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    ci = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    verdict: Verdict = "no claim"
    if ci.lo is not None and ci.hi is not None and ci.n > 1:
        if ci.lo > 0:
            verdict = "improved" if higher_is_better else "regressed"
        elif ci.hi < 0:
            verdict = "regressed" if higher_is_better else "improved"
    return PairedResult(ci, verdict, higher_is_better)


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Agreement between two raters beyond chance. None when it is undefined."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    labels = sorted(set(a) | set(b))
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)
