"""One structured audit event per request: who asked, what came back, how it went.

The question text is never logged, only its hash; tokens and headers are never logged.
Every event goes to the ``eka.audit`` logger and, when a sink is configured, to the hash-chained
audit file (ADR-027).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eka.observability.telemetry import Telemetry

audit_log = logging.getLogger("eka.audit")


def question_hash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


def emit(
    *,
    request_id: str,
    subject: str | None,
    outcome: str,
    latency_ms: float,
    question: str | None = None,
    retriever: str | None = None,
    chunk_ids: list[str] | None = None,
    shown_chunk_ids: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    telemetry: Telemetry | None = None,
) -> None:
    event = {
        "event": "query",
        "request_id": request_id,
        "subject": subject,
        "outcome": outcome,
        "latency_ms": round(latency_ms, 1),
        "question_sha256": question_hash(question) if question is not None else None,
        "retriever": retriever,
        "retrieved_chunk_ids": chunk_ids or [],
        "shown_chunk_ids": shown_chunk_ids or [],
        **(extra or {}),
    }
    audit_log.info(json.dumps(event, sort_keys=True))
    if telemetry is not None:
        telemetry.record(event)


def emit_event(kind: str, telemetry: Telemetry | None = None, **fields: Any) -> None:
    """A record that is not a query: service start, a rejected token, an ingest run."""
    event = {"event": kind, **fields}
    audit_log.info(json.dumps(event, sort_keys=True, default=str))
    if telemetry is not None:
        telemetry.record(event)
