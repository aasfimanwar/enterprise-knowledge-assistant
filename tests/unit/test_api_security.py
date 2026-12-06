from __future__ import annotations

import pytest

from eka.api.security import MAX_BUCKETS, RateLimiter, bearer_token
from tests.auth_helpers import Clock


@pytest.mark.parametrize(
    ("header", "token"),
    [
        ("Bearer abc.def.ghi", "abc.def.ghi"),
        ("bearer abc", "abc"),
        ("BEARER   abc  ", "abc"),
        (None, None),
        ("", None),
        ("Bearer", None),
        ("Bearer ", None),
        ("Basic dXNlcjpwYXNz", None),
        ("Bearer a b", None),
        ("abc.def.ghi", None),
    ],
)
def test_bearer_token_parsing(header: str | None, token: str | None) -> None:
    assert bearer_token(header) == token


def test_the_burst_is_spent_then_requests_wait_for_the_refill() -> None:
    clock = Clock()
    limiter = RateLimiter(rate_per_min=60, burst=3, clock=clock)  # one token a second
    assert [limiter.allow("a")[0] for _ in range(3)] == [True, True, True]
    allowed, wait = limiter.allow("a")
    assert not allowed and 0.9 < wait <= 1.0
    clock.now = 0.5
    assert limiter.allow("a")[0] is False
    clock.now = 1.0
    assert limiter.allow("a")[0] is True


def test_subjects_have_separate_buckets_and_the_bucket_never_overfills() -> None:
    clock = Clock()
    limiter = RateLimiter(rate_per_min=60, burst=2, clock=clock)
    assert limiter.allow("a")[0] and limiter.allow("a")[0] and not limiter.allow("a")[0]
    assert limiter.allow("b")[0]
    clock.now = 3600  # an hour idle still only restores the burst
    assert [limiter.allow("a")[0] for _ in range(3)] == [True, True, False]


def test_a_zero_rate_never_refills_and_reports_a_finite_wait() -> None:
    limiter = RateLimiter(rate_per_min=0, burst=1, clock=Clock())
    assert limiter.allow("a")[0] is True
    allowed, wait = limiter.allow("a")
    assert not allowed and wait == 60.0


def test_the_bucket_table_is_bounded() -> None:
    clock = Clock()
    limiter = RateLimiter(rate_per_min=60, burst=1, clock=clock)
    for i in range(MAX_BUCKETS + 50):
        clock.now = i
        limiter.allow(f"user-{i}")
    assert len(limiter._buckets) <= MAX_BUCKETS
