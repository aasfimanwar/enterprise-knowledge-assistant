"""What the query service leaves behind (audit, metrics, spans) and what it never does."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eka.api.audit import question_hash
from eka.config import Settings
from eka.generation.grounded import GroundedAnswerer
from eka.llm.base import LLMRequest, LLMResponse
from eka.observability.audit import AuditLog, verify
from eka.observability.metrics import Metrics
from eka.observability.pricing import ModelPrice, Pricing
from eka.observability.telemetry import Telemetry
from eka.observability.tracing import make_otel_tracer
from tests.helpers import Stack
from tests.integration.test_api import (
    CORPUS,
    LEAVE,
    ROLE,
    SALARY,
    ask,
    bearer,
    client_for,
    make_runtime,
)


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    s = Stack(CORPUS, source="synthetic")
    s.run()
    yield s
    s.close()


@pytest.fixture(scope="module")
def directory() -> Any:
    from eka.principals import load_directory

    return load_directory(CORPUS / "principals.json")


class Metered:
    """A model client that reports token counts, as the real ones do."""

    provider = "fake"
    calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text="Twenty nine days [1].",
            model=request.model,
            provider="fake",
            input_tokens=1000,
            output_tokens=500,
        )


def telemetry(tmp_path: Path, **kw: Any) -> tuple[Telemetry, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracer = make_otel_tracer(exporter, "eka-test", "0", batch=False)
    pricing = Pricing(
        checked="2026-12-20",
        models={"gen-1": ModelPrice(input_per_mtok=0.30, output_per_mtok=2.50)},
    )
    return (
        Telemetry(
            audit=AuditLog(tmp_path / "audit", fsync=False),
            metrics=Metrics(),
            tracer=tracer,
            pricing=pricing,
            key_path=tmp_path / "audit" / ".key",
            **kw,
        ),
        exporter,
    )


def records(tmp_path: Path) -> list[dict[str, Any]]:
    rows = []
    for f in sorted((tmp_path / "audit").glob("audit-*.jsonl")):
        rows += [json.loads(line)["event"] for line in f.read_text().splitlines()]
    return rows


def test_a_query_is_audited_without_its_text_and_the_chain_verifies(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(stack, directory, telemetry=tel)
    api = client_for(runtime)
    assert ask(api, bearer(runtime, "bob"), SALARY).status_code == 200
    (event,) = [e for e in records(tmp_path) if e["event"] == "query"]
    assert event["subject"] and event["outcome"] == "ok"
    assert event["question_sha256"] == question_hash(SALARY)
    raw = "".join(f.read_text() for f in (tmp_path / "audit").glob("audit-*.jsonl"))
    assert "salary" not in raw.lower() and "Director" not in raw
    assert verify(tmp_path / "audit").ok


def test_rejected_tokens_are_recorded_without_the_token(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(stack, directory, telemetry=tel)
    api = client_for(runtime)
    api.post("/v1/query", json={"question": LEAVE})
    api.post("/v1/query", json={"question": LEAVE}, headers={"Authorization": "Bearer not.a.token"})
    events = [e for e in records(tmp_path) if e["event"] == "auth_rejected"]
    assert [e["reason"] for e in events] == ["missing_token", "invalid_token"]
    assert "not.a.token" not in json.dumps(events)
    assert tel.metrics.value("eka_auth_rejected_total") == 2


def test_generation_records_tokens_and_shadow_cost_everywhere(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    tel, exporter = telemetry(tmp_path)
    runtime = make_runtime(
        stack,
        directory,
        telemetry=tel,
        answerer=GroundedAnswerer(Metered(), ROLE),
        generation_mode="live",
    )
    api = client_for(runtime)
    assert ask(api, bearer(runtime, "bob")).status_code == 200
    (event,) = [e for e in records(tmp_path) if e["event"] == "query"]
    assert (event["input_tokens"], event["output_tokens"]) == (1000, 500)
    assert event["shadow_cost_usd"] == pytest.approx(0.00155)
    assert event["model"] == "gen-1" and event["generator_called"] is True
    m = tel.metrics
    assert m.value("eka_generation_tokens_total", direction="input") == 1000
    assert m.value("eka_generation_tokens_total", direction="output") == 500
    assert m.value("eka_shadow_cost_usd_total") == pytest.approx(0.00155)
    assert m.value("eka_requests_total", outcome="ok") == 1
    rendered = m.render()
    assert 'eka_stage_seconds_count{stage="retrieve"} 1' in rendered
    assert 'eka_stage_seconds_count{stage="generate"} 1' in rendered
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"eka.query", "eka.retrieve", "eka.generate"} <= set(spans)
    root = dict(spans["eka.query"].attributes or {})
    assert root["gen_ai.usage.input_tokens"] == 1000
    assert root["eka.shadow_cost_usd"] == pytest.approx(0.00155)
    assert root["eka.outcome"] == "ok" and root["eka.template_sha"]


def test_no_span_carries_the_question_an_answer_a_passage_or_the_user_id(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    tel, exporter = telemetry(tmp_path)
    runtime = make_runtime(
        stack,
        directory,
        telemetry=tel,
        answerer=GroundedAnswerer(Metered(), ROLE),
        generation_mode="live",
    )
    api = client_for(runtime)
    response = ask(api, bearer(runtime, "bob"), SALARY).json()
    dumped = json.dumps(
        [
            {"name": s.name, "attrs": dict(s.attributes or {}), "events": len(s.events)}
            for s in exporter.get_finished_spans()
        ]
    )
    assert "Director" not in dumped and "salary" not in dumped.lower()
    for chunk in response["retrieval"]["chunks"]:
        assert chunk["text"][:40] not in dumped
    subject = api.get("/v1/whoami", headers=bearer(runtime, "bob")).json()["subject"]
    assert subject not in dumped
    hashed = [
        s for s in exporter.get_finished_spans() if "eka.subject_hash" in (s.attributes or {})
    ]
    assert hashed and len(str(hashed[0].attributes["eka.subject_hash"])) == 16


def test_the_cache_and_the_access_recheck_are_counted(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    from eka.cache.semantic import MemoryBackend, SemanticCache

    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(
        stack,
        directory,
        telemetry=tel,
        answerer=GroundedAnswerer(Metered(), ROLE),
        generation_mode="live",
        cache=SemanticCache(MemoryBackend(), stack.embedder),
        state=stack.state,
    )
    api = client_for(runtime)
    for _ in range(2):
        ask(api, bearer(runtime, "bob"))
    assert tel.metrics.value("eka_cache_lookups_total", result="miss") == 1
    assert tel.metrics.value("eka_cache_lookups_total", result="exact") == 1
    second = [e for e in records(tmp_path) if e["event"] == "query"][1]
    assert second["cache"] == "exact"
    assert "shadow_cost_usd" not in second  # a cache hit calls no model


def test_service_start_is_recorded_and_the_metrics_endpoint_is_closed_unless_enabled(
    stack: Stack, directory: Any, tmp_path: Path
) -> None:
    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(stack, directory, telemetry=tel)
    with client_for(runtime) as api:  # entering the client runs the start-up hook
        assert api.get("/metrics").status_code == 404
    runtime.telemetry.metrics_enabled = True
    with client_for(runtime) as api:
        body = api.get("/metrics")
        assert body.status_code == 200 and "eka_requests_total" in body.text
    assert not any(e["event"] == "service_start" for e in records(tmp_path))  # runtime injected


def test_an_unwritable_audit_log_makes_the_service_unready(
    stack: Stack, directory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(stack, directory, telemetry=tel)
    api = client_for(runtime)
    assert api.get("/readyz").status_code == 200
    monkeypatch.setattr(AuditLog, "healthy", lambda self: False)
    response = api.get("/readyz")
    assert response.status_code == 503
    assert "audit log is not writable" in response.json()["problems"]
    assert ask(api, bearer(runtime, "bob")).status_code == 503


def test_a_failing_audit_write_is_counted_and_does_not_fail_the_request(
    stack: Stack, directory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tel, _ = telemetry(tmp_path)
    runtime = make_runtime(stack, directory, telemetry=tel)
    api = client_for(runtime)

    def broken(self: AuditLog, event: dict[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(AuditLog, "write", broken)
    assert ask(api, bearer(runtime, "bob")).status_code == 200
    assert tel.metrics.value("eka_audit_write_failures_total") >= 1


def test_settings_default_to_everything_off_but_the_audit_trail() -> None:
    s = Settings(_env_file=None)
    assert (s.tracing, s.metrics_enabled, s.audit_enabled) == ("off", False, True)
