from __future__ import annotations

import pytest

from eka.evals.stats import bootstrap_ci, cohens_kappa, paired_bootstrap, percentile


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([7], 99) == 7
    assert percentile([], 50) is None


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible() -> None:
    values = [1.0] * 30 + [0.0] * 20
    a = bootstrap_ci(values, seed=3)
    assert a.mean == pytest.approx(0.6)
    assert a.lo is not None and a.hi is not None
    assert a.lo < 0.6 < a.hi
    assert a.lo > 0.4 and a.hi < 0.8
    assert bootstrap_ci(values, seed=3) == a


def test_degenerate_samples_have_zero_width_or_no_interval() -> None:
    assert bootstrap_ci([1.0, 1.0, 1.0]).lo == 1.0
    empty = bootstrap_ci([])
    assert empty.mean is None and empty.n == 0
    assert "no cases" in empty.fmt()


def test_paired_bootstrap_claims_only_when_the_interval_excludes_zero() -> None:
    a = [0.0] * 40
    better = [1.0] * 40
    assert paired_bootstrap(a, better).verdict == "improved"
    assert paired_bootstrap(better, a).verdict == "regressed"
    # lower-is-better flips the meaning of the same difference
    assert paired_bootstrap(a, better, higher_is_better=False).verdict == "regressed"
    noisy_a = [1.0, 0.0] * 20
    noisy_b = [0.0, 1.0] * 20
    assert paired_bootstrap(noisy_a, noisy_b).verdict == "no claim"
    assert paired_bootstrap(noisy_a, noisy_a).verdict == "no claim"


def test_paired_samples_must_align() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_cohens_kappa() -> None:
    assert cohens_kappa(["y", "n", "y", "n"], ["y", "n", "y", "n"]) == 1.0
    assert cohens_kappa(["y", "n", "y", "n"], ["n", "y", "n", "y"]) == -1.0
    assert cohens_kappa(["y", "y"], ["y", "y"]) is None  # no variation: undefined
    assert cohens_kappa([], []) is None
