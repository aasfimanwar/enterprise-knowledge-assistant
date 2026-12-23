"""Tracing: what is sent, what is refused, and how Langfuse is addressed."""

from __future__ import annotations

import base64

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from eka.config import Settings
from eka.observability.tracing import (
    NoopTracer,
    attribute_allowed,
    build_tracer,
    langfuse_headers,
    make_otel_tracer,
)


def tracer() -> tuple[object, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    t = make_otel_tracer(exporter, "eka-test", "0", batch=False)
    return t, exporter


@pytest.mark.parametrize(
    "name",
    [
        "eka.question",
        "eka.answer_text",
        "gen_ai.prompt",
        "gen_ai.completion",
        "eka.passage_text",
        "http.request.header.authorization",
        "eka.access_token",
        "eka.client_secret",
        "random.attribute",
        "user.email",
    ],
)
def test_attributes_that_could_carry_content_or_secrets_are_refused(name: str) -> None:
    assert not attribute_allowed(name)


@pytest.mark.parametrize(
    "name",
    ["eka.outcome", "eka.latency_ms", "gen_ai.usage.input_tokens", "gen_ai.request.model"],
)
def test_plain_measurements_are_allowed(name: str) -> None:
    assert attribute_allowed(name)


def test_spans_nest_carry_allowed_attributes_and_drop_the_rest() -> None:
    t, exporter = tracer()
    root = t.start("eka.query", **{"eka.request_id": "r1", "eka.question": "salary?"})  # type: ignore[attr-defined]
    child = root.child("eka.retrieve", **{"eka.chunks": 5, "eka.answer": "x"})
    child.end()
    root.set(**{"eka.outcome": "ok", "eka.cache.kind": None})
    root.end()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"eka.query", "eka.retrieve"}
    assert spans["eka.retrieve"].parent is not None
    assert spans["eka.retrieve"].parent.span_id == spans["eka.query"].context.span_id
    assert dict(spans["eka.query"].attributes or {}) == {
        "eka.request_id": "r1",
        "eka.outcome": "ok",
    }
    assert dict(spans["eka.retrieve"].attributes or {}) == {"eka.chunks": 5}


def test_an_error_ends_the_span_with_an_error_status_and_ending_twice_is_harmless() -> None:
    t, exporter = tracer()
    span = t.start("eka.query")  # type: ignore[attr-defined]
    span.end(error="error:retrieval")
    span.end()
    (finished,) = exporter.get_finished_spans()
    assert finished.status.status_code.name == "ERROR"


def test_langfuse_headers_in_both_documented_styles() -> None:
    basic = Settings(
        _env_file=None,
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key=SecretStr("sk-lf-2"),
    )
    h = langfuse_headers(basic)
    assert h["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    assert h["x-langfuse-ingestion-version"] == "4"
    bearer = Settings(
        _env_file=None, langfuse_secret_key=SecretStr("sk-lf-2"), langfuse_project_id="proj"
    )
    hb = langfuse_headers(bearer)
    assert hb["Authorization"] == "Bearer sk-lf-2" and hb["langfuse-project-id"] == "proj"


def test_tracing_stays_off_when_not_configured_or_keys_are_missing() -> None:
    assert isinstance(build_tracer(Settings(_env_file=None), "0"), NoopTracer)
    no_keys = Settings(_env_file=None, tracing="langfuse")
    assert isinstance(build_tracer(no_keys, "0"), NoopTracer)
    blank = Settings(
        _env_file=None,
        tracing="langfuse",
        langfuse_public_key="pk",
        langfuse_secret_key=SecretStr(""),  # what compose passes when the variable is unset
    )
    assert isinstance(build_tracer(blank, "0"), NoopTracer)
    only_public = Settings(_env_file=None, tracing="langfuse", langfuse_public_key="pk")
    assert isinstance(build_tracer(only_public, "0"), NoopTracer)


def test_langfuse_tracing_is_built_when_both_keys_are_present() -> None:
    settings = Settings(
        _env_file=None,
        tracing="langfuse",
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key=SecretStr("sk-lf-2"),
    )
    built = build_tracer(settings, "0")
    assert built.enabled
    built.shutdown()  # type: ignore[attr-defined]


def test_processor_import_is_available() -> None:
    assert SimpleSpanProcessor is not None
