"""One pass over a parsed document: invisible characters, instructions aimed at the model, then
personal data (ADR-028). The original file is untouched; only what is indexed changes."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

from eka.documents import Block, ParsedDocument
from eka.security.injection import neutralise
from eka.security.invisible import strip_invisible
from eka.security.policy import SecurityPolicy
from eka.security.redact import Redactor

log = logging.getLogger(__name__)


@dataclass
class SanitiseReport:
    redactions: Counter[str] = field(default_factory=Counter)
    injections: Counter[str] = field(default_factory=Counter)
    invisible_removed: int = 0

    def merge(self, other: SanitiseReport) -> None:
        self.redactions.update(other.redactions)
        self.injections.update(other.injections)
        self.invisible_removed += other.invisible_removed

    @property
    def changed(self) -> bool:
        return bool(self.redactions or self.injections or self.invisible_removed)


class Sanitiser:
    def __init__(self, policy: SecurityPolicy) -> None:
        self.policy = policy
        self.fingerprint = policy.fingerprint()
        self._redactor = Redactor(policy.redact)

    def text(self, text: str) -> tuple[str, SanitiseReport]:
        report = SanitiseReport()
        cleaned = strip_invisible(text)
        report.invisible_removed = len(text) - len(cleaned)
        if self.policy.injection.enabled:
            cleaned, report.injections = neutralise(cleaned)
        cleaned, report.redactions = self._redactor.redact(cleaned)
        return cleaned, report

    def document(self, parsed: ParsedDocument, uri: str) -> tuple[ParsedDocument, SanitiseReport]:
        total = SanitiseReport()
        blocks: list[Block] = []
        for block in parsed.blocks:
            cleaned, report = self.text(block.text)
            total.merge(report)
            if cleaned.strip():
                blocks.append(block.model_copy(update={"text": cleaned}))
        title = parsed.title
        if title:
            title, report = self.text(title)
            total.merge(report)
        if total.injections:
            log.warning(
                "removed instruction-like text from %s: %s",
                uri,
                dict(total.injections),
            )
        return parsed.model_copy(update={"blocks": blocks, "title": title or None}), total
