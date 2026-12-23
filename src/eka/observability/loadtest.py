"""A small load test for the query service, using the standard library only.

It replays golden-set questions, each as the user the case names, so the mix of permissions and
refusals is realistic. The result is a measurement of THIS deployment on THIS machine with THIS
model profile: record all three next to the number.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

#: (token, question) -> (HTTP status, seconds)
Send = Callable[[str, str], tuple[int, float]]


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[rank]


@dataclass
class LoadResult:
    wall_s: float
    statuses: Counter[int] = field(default_factory=Counter)
    ok_latencies_s: list[float] = field(default_factory=list)
    all_latencies_s: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        def ms(value: float) -> float | None:
            return None if math.isnan(value) else round(value * 1000, 1)

        total = sum(self.statuses.values())
        ok = self.statuses.get(200, 0)
        return {
            "requests": total,
            "ok": ok,
            "refused_429": self.statuses.get(429, 0),
            "unavailable_503": self.statuses.get(503, 0),
            "other": {
                str(k): v for k, v in sorted(self.statuses.items()) if k not in {200, 429, 503}
            },
            "wall_seconds": round(self.wall_s, 2),
            "requests_per_second": round(total / self.wall_s, 2) if self.wall_s else None,
            "ok_per_second": round(ok / self.wall_s, 2) if self.wall_s else None,
            "ok_latency_ms": {
                "p50": ms(percentile(self.ok_latencies_s, 50)),
                "p95": ms(percentile(self.ok_latencies_s, 95)),
                "p99": ms(percentile(self.ok_latencies_s, 99)),
                "max": ms(max(self.ok_latencies_s, default=math.nan)),
            },
        }


def run_load(
    send: Send,
    work: Sequence[tuple[str, str]],
    *,
    concurrency: int,
    total: int,
) -> LoadResult:
    """Send ``total`` requests, cycling through ``work`` (token, question) pairs."""
    if not work:
        raise ValueError("no work to send")
    lock = threading.Lock()
    statuses: Counter[int] = Counter()
    ok: list[float] = []
    every: list[float] = []

    def one(index: int) -> None:
        token, question = work[index % len(work)]
        status, seconds = send(token, question)
        with lock:
            statuses[status] += 1
            every.append(seconds)
            if status == 200:
                ok.append(seconds)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(total)))
    return LoadResult(time.perf_counter() - started, statuses, ok, every)


def http_send(base_url: str, timeout: float = 60.0) -> Send:
    def send(token: str, question: str) -> tuple[int, float]:
        body = json.dumps({"question": question}).encode()
        req = urllib.request.Request(  # noqa: S310
            f"{base_url.rstrip('/')}/v1/query",
            data=body,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                resp.read()
                status = resp.status
        except urllib.error.HTTPError as exc:
            exc.read()
            status = exc.code
        except (urllib.error.URLError, TimeoutError, OSError):
            status = 0  # no answer at all
        return status, time.perf_counter() - started

    return send


def mint_token(base_url: str, user: str) -> str:
    req = urllib.request.Request(  # noqa: S310
        f"{base_url.rstrip('/')}/dev-issuer/token",
        data=json.dumps({"user": user}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
        return str(json.load(resp)["access_token"])
