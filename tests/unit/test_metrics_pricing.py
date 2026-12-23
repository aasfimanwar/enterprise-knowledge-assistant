"""Metrics rendering, label discipline and shadow pricing."""

from __future__ import annotations

from pathlib import Path

import pytest

from eka.llm.config import load_llm_config
from eka.observability.metrics import Metrics
from eka.observability.pricing import ModelPrice, Pricing, load_pricing


def test_counters_and_histograms_render_in_prometheus_format() -> None:
    m = Metrics()
    m.inc("eka_requests_total", outcome="ok")
    m.inc("eka_requests_total", 2, outcome="ok")
    m.inc("eka_requests_total", outcome="rate_limited")
    m.observe("eka_request_seconds", 0.03)
    m.observe("eka_request_seconds", 3.0)
    text = m.render()
    assert 'eka_requests_total{outcome="ok"} 3' in text
    assert 'eka_requests_total{outcome="rate_limited"} 1' in text
    assert "# TYPE eka_request_seconds histogram" in text
    assert 'eka_request_seconds_bucket{le="0.05"} 1' in text
    assert 'eka_request_seconds_bucket{le="5"} 2' in text
    assert 'eka_request_seconds_bucket{le="+Inf"} 2' in text
    assert "eka_request_seconds_count 2" in text
    assert m.value("eka_requests_total", outcome="ok") == 3


def test_only_declared_metrics_of_the_right_kind_are_accepted() -> None:
    m = Metrics()
    with pytest.raises(KeyError):
        m.inc("made_up_total")
    with pytest.raises(KeyError):
        m.inc("eka_request_seconds")  # a histogram, not a counter
    with pytest.raises(KeyError):
        m.observe("eka_requests_total", 1.0)


def test_label_values_are_escaped() -> None:
    m = Metrics()
    m.inc("eka_requests_total", outcome='a"b\nc')
    assert 'outcome="a\\"b\\nc"' in m.render()


def test_cost_needs_a_price_and_known_token_counts() -> None:
    p = Pricing(
        checked="2026-12-20",
        models={"m": ModelPrice(input_per_mtok=0.30, output_per_mtok=2.50)},
    )
    assert p.cost("m", 1000, 500) == pytest.approx(0.00155)
    assert p.cost("other", 1000, 500) is None
    assert p.cost("m", None, 500) is None


def test_every_model_the_system_calls_has_a_price() -> None:
    config = load_llm_config()
    pricing = load_pricing()
    models = {role.model for role in (config.generator, config.judge)}
    assert models <= set(pricing.models), models - set(pricing.models)
    assert Path("config/pricing.yaml").exists()


def test_load_result_percentiles_and_status_counts() -> None:
    from collections import Counter

    from eka.observability.loadtest import LoadResult, percentile, run_load

    assert percentile([0.1, 0.2, 0.3, 0.4], 50) == 0.2
    assert percentile([], 50) != percentile([], 50)  # nan
    result = LoadResult(2.0, Counter({200: 3, 429: 1}), [0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.05])
    s = result.summary()
    assert (s["requests"], s["ok"], s["refused_429"]) == (4, 3, 1)
    assert s["requests_per_second"] == 2.0 and s["ok_latency_ms"]["p50"] == 200.0

    calls: list[tuple[str, str]] = []

    def send(token: str, question: str) -> tuple[int, float]:
        calls.append((token, question))
        return (200 if token == "a" else 429), 0.01  # noqa: S105

    out = run_load(send, [("a", "q1"), ("b", "q2")], concurrency=3, total=10)
    assert sum(out.statuses.values()) == 10 and out.statuses[200] == 5 and len(calls) == 10
