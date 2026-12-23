"""The observability pieces the API uses, built once and handed around together."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eka.config import Settings
from eka.observability.audit import AuditLog
from eka.observability.metrics import Metrics
from eka.observability.pricing import Pricing, load_pricing
from eka.observability.tracing import NoopTracer, Tracer, build_tracer

log = logging.getLogger(__name__)


@dataclass
class Telemetry:
    audit: AuditLog | None = None
    metrics: Metrics = field(default_factory=Metrics)
    tracer: Tracer = field(default_factory=NoopTracer)
    pricing: Pricing | None = None
    metrics_enabled: bool = False
    key_path: Path | None = None
    _key: bytes | None = field(default=None, repr=False)

    def pseudonym(self, subject: str) -> str:
        """A stable, non-reversible stand-in for a user id, safe to send to a tracing service.
        Keyed with a secret kept beside the audit log, so ids cannot be guessed from the output."""
        if self._key is None:
            self._key = _load_key(self.key_path)
        return hmac.new(self._key, subject.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def record(self, event: dict[str, Any]) -> None:
        """Write an audit record. A failure is counted and logged, never raised into a request;
        ``/readyz`` turns unready when the audit directory stops being writable."""
        if self.audit is None:
            return
        try:
            self.audit.write(event)
        except OSError:
            self.metrics.inc("eka_audit_write_failures_total")
            log.error("audit record could not be written", exc_info=True)

    def audit_problem(self) -> str | None:
        if self.audit is not None and not self.audit.healthy():
            return "audit log is not writable"
        return None


def _load_key(path: Path | None) -> bytes:
    if path is None:
        return secrets.token_bytes(32)
    try:
        if path.exists():
            return bytes.fromhex(path.read_text(encoding="ascii").strip())
        key = secrets.token_bytes(32)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(key.hex())
        return key
    except (OSError, ValueError):
        log.warning("pseudonym key could not be stored; using one for this run only")
        return secrets.token_bytes(32)


def build_telemetry(settings: Settings, version: str) -> tuple[Telemetry, list[str]]:
    problems: list[str] = []
    audit: AuditLog | None = None
    if settings.audit_enabled:
        try:
            audit = AuditLog(settings.audit_dir)
        except OSError as exc:
            problems.append(f"audit log cannot be opened: {exc.__class__.__name__}")
    pricing: Pricing | None = None
    try:
        pricing = load_pricing()
    except (OSError, ValueError):
        log.warning("config/pricing.yaml could not be read; cost estimates are off")
    telemetry = Telemetry(
        audit=audit,
        tracer=build_tracer(settings, version),
        pricing=pricing,
        metrics_enabled=settings.metrics_enabled,
        key_path=settings.audit_dir / ".pseudonym_key",
    )
    return telemetry, problems
