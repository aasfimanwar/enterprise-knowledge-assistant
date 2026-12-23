"""Tracing through OpenTelemetry, off unless configured (ADR-027).

Spans carry identifiers, timings, counts, model names and token numbers. They never carry a
question, an answer, a passage or a credential: ``Span.set`` drops any attribute whose name says it
would, so a later careless edit cannot start sending content to a third party.
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Protocol

from eka.config import Settings

log = logging.getLogger(__name__)

ALLOWED_PREFIXES = ("eka.", "gen_ai.", "langfuse.", "http.", "service.")
#: Words that mean content or secrets. An attribute name containing one is refused.
FORBIDDEN_WORDS = (
    "question",
    "answer",
    "prompt",
    "completion",
    "text",
    "content",
    "passage",
    "authorization",
    "token",
    "secret",
    "password",
)
#: Allowed despite containing a forbidden word: they are counts, not content.
ALLOWED_EXACT = frozenset(
    {"gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "eka.cache.kind"}
)


def attribute_allowed(name: str) -> bool:
    if name in ALLOWED_EXACT:
        return True
    lowered = name.lower()
    return lowered.startswith(ALLOWED_PREFIXES) and not any(w in lowered for w in FORBIDDEN_WORDS)


class Span(Protocol):
    def set(self, **attributes: Any) -> None: ...

    def child(self, name: str, **attributes: Any) -> Span: ...

    def end(self, error: str | None = None) -> None: ...


class Tracer(Protocol):
    enabled: bool

    def start(self, name: str, **attributes: Any) -> Span: ...


class _NoopSpan:
    def set(self, **attributes: Any) -> None:
        return None

    def child(self, name: str, **attributes: Any) -> _NoopSpan:
        return self

    def end(self, error: str | None = None) -> None:
        return None


class NoopTracer:
    enabled = False

    def start(self, name: str, **attributes: Any) -> _NoopSpan:
        return _NoopSpan()


class OtelSpan:
    def __init__(self, tracer: Any, name: str, parent: Any | None, attributes: dict[str, Any]):
        from opentelemetry import trace

        context = trace.set_span_in_context(parent) if parent is not None else None
        self._tracer = tracer
        self._span = tracer.start_span(name, context=context)
        self._ended = False
        self.set(**attributes)

    def set(self, **attributes: Any) -> None:
        for name, value in attributes.items():
            if value is None:
                continue
            if not attribute_allowed(name):
                log.debug("span attribute %r not allowed; dropped", name)
                continue
            self._span.set_attribute(name, value)

    def child(self, name: str, **attributes: Any) -> OtelSpan:
        return OtelSpan(self._tracer, name, self._span, attributes)

    def end(self, error: str | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        if error is not None:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_status(Status(StatusCode.ERROR, error))
        self._span.end()


class OtelTracer:
    enabled = True

    def __init__(self, provider: Any, service_version: str) -> None:
        self.provider = provider
        self._tracer = provider.get_tracer("eka", service_version)

    def start(self, name: str, **attributes: Any) -> OtelSpan:
        return OtelSpan(self._tracer, name, None, attributes)

    def shutdown(self) -> None:
        self.provider.shutdown()


def make_otel_tracer(exporter: Any, service_name: str, version: str, *, batch: bool) -> OtelTracer:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name, "service.version": version})
    )
    provider.add_span_processor(
        BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    )
    return OtelTracer(provider, version)


def langfuse_headers(settings: Settings) -> dict[str, str]:
    """Basic auth with both keys, or Bearer with the secret key plus the project id (both are
    documented by Langfuse). Spans are sent complete, in the v4 ingestion format."""
    assert settings.langfuse_secret_key is not None  # noqa: S101  checked by the caller
    secret = settings.langfuse_secret_key.get_secret_value()
    headers = {"x-langfuse-ingestion-version": "4"}
    if settings.langfuse_project_id:
        headers["Authorization"] = f"Bearer {secret}"
        headers["langfuse-project-id"] = settings.langfuse_project_id
    else:
        public = settings.langfuse_public_key or ""
        raw = base64.b64encode(f"{public}:{secret}".encode()).decode()
        headers["Authorization"] = f"Basic {raw}"
    return headers


def build_tracer(settings: Settings, version: str) -> Tracer:
    mode = settings.tracing
    if mode == "off":
        return NoopTracer()
    try:
        if mode == "console":
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter

            return make_otel_tracer(ConsoleSpanExporter(), "eka-api", version, batch=False)
        secret = settings.langfuse_secret_key
        if (
            secret is None
            or not secret.get_secret_value().strip()
            or (not settings.langfuse_public_key and not settings.langfuse_project_id)
        ):
            log.warning("tracing is set to langfuse but its keys are not; tracing stays off")
            return NoopTracer()
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = f"{settings.langfuse_host.rstrip('/')}/api/public/otel/v1/traces"
        exporter = OTLPSpanExporter(endpoint=endpoint, headers=langfuse_headers(settings))
        return make_otel_tracer(exporter, "eka-api", version, batch=True)
    except ImportError:
        log.warning("tracing needs the 'otel' extra (uv sync --extra otel); tracing stays off")
        return NoopTracer()
