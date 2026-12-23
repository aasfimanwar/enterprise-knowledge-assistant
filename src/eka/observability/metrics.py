"""In-process counters and histograms, in Prometheus text format.

No label ever carries a user, a question, a document or a path: only fixed words such as an outcome
or a cache result. That keeps the numbers safe to scrape and the series count bounded.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from typing import Any

SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

#: name -> (type, help, buckets for histograms)
METRICS: dict[str, tuple[str, str, tuple[float, ...]]] = {
    "eka_requests_total": ("counter", "Query requests by outcome.", ()),
    "eka_request_seconds": ("histogram", "Time to answer a query request.", SECONDS),
    "eka_stage_seconds": ("histogram", "Time in one stage of a query.", SECONDS),
    "eka_cache_lookups_total": ("counter", "Answer cache lookups by result.", ()),
    "eka_generation_tokens_total": ("counter", "Model tokens used, by direction.", ()),
    "eka_shadow_cost_usd_total": ("counter", "Estimated list-price cost of model calls.", ()),
    "eka_acl_recheck_removed_total": ("counter", "Chunks the access re-check removed.", ()),
    "eka_audit_write_failures_total": ("counter", "Audit records that could not be written.", ()),
    "eka_auth_rejected_total": ("counter", "Requests refused for a bad or missing token.", ()),
}

_Key = tuple[str, tuple[tuple[str, str], ...]]


def _labels(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, str(v)) for k, v in labels.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[_Key, float] = {}
        self._hist: dict[_Key, list[float]] = {}  # bucket counts..., then sum, then count

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        if name not in METRICS or METRICS[name][0] != "counter":
            raise KeyError(name)
        key = (name, _labels(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, **labels: str) -> None:
        if name not in METRICS or METRICS[name][0] != "histogram":
            raise KeyError(name)
        buckets = METRICS[name][2]
        key = (name, _labels(labels))
        with self._lock:
            row = self._hist.setdefault(key, [0.0] * (len(buckets) + 2))
            index = bisect_left(buckets, value)
            if index < len(buckets):
                row[index] += 1
            row[-2] += value
            row[-1] += 1

    def value(self, name: str, **labels: str) -> float:
        with self._lock:
            return self._counters.get((name, _labels(labels)), 0.0)

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, (kind, help_text, buckets) in METRICS.items():
                lines += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]
                if kind == "counter":
                    for (n, labels), value in sorted(self._counters.items()):
                        if n == name:
                            lines.append(f"{name}{_fmt(labels)} {value:g}")
                    continue
                for (n, labels), row in sorted(self._hist.items()):
                    if n != name:
                        continue
                    running = 0.0
                    for bound, count in zip(buckets, row, strict=False):
                        running += count
                        lines.append(f"{name}_bucket{_fmt(labels, le=f'{bound:g}')} {running:g}")
                    lines.append(f"{name}_bucket{_fmt(labels, le='+Inf')} {row[-1]:g}")
                    lines.append(f"{name}_sum{_fmt(labels)} {row[-2]:g}")
                    lines.append(f"{name}_count{_fmt(labels)} {row[-1]:g}")
        return "\n".join(lines) + "\n"


def _fmt(labels: tuple[tuple[str, str], ...], **extra: Any) -> str:
    pairs = [*labels, *extra.items()]
    if not pairs:
        return ""
    return "{" + ",".join(f'{k}="{_escape(str(v))}"' for k, v in pairs) + "}"
