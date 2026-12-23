"""Checks on what a model says before anyone sees it (ADR-028).

A model can be talked into writing things a reader's software will act on: an image address that
reports back when it loads, HTML, a link that runs script, an address that belongs to someone's
private record. None of that is needed in a plain-text answer with citations, so it is removed
here whatever the model was told.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from eka.security.invisible import strip_invisible
from eka.security.policy import SecurityPolicy
from eka.security.redact import Redactor

_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_HTML = re.compile(r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9\-]*(?:\s[^<>]*)?/?>", re.DOTALL)
_LINK = re.compile(r"\[([^\]]*)\]\(\s*([^)\s]*)[^)]*\)")


@dataclass
class OutputReport:
    images: int = 0
    html: int = 0
    links: int = 0
    invisible: int = 0
    redactions: Counter[str] = field(default_factory=Counter)

    @property
    def changed(self) -> bool:
        return bool(self.images or self.html or self.links or self.invisible or self.redactions)


def default_cleaner() -> AnswerCleaner | None:
    """The cleaner the policy in config/security.yaml asks for, or None if it is switched off."""
    from eka.security.policy import load_security_policy

    return AnswerCleaner.from_policy(load_security_policy())


class AnswerCleaner:
    def __init__(self, redactor: Redactor | None = None) -> None:
        self._redactor = redactor

    @classmethod
    def from_policy(cls, policy: SecurityPolicy) -> AnswerCleaner | None:
        if not policy.sanitise_answers:
            return None
        return cls(Redactor(policy.redact))

    def clean(self, text: str) -> tuple[str, OutputReport]:
        report = OutputReport()
        cleaned = strip_invisible(text)
        report.invisible = len(text) - len(cleaned)

        def image(match: re.Match[str]) -> str:
            report.images += 1
            return match.group(1)

        cleaned = _IMAGE.sub(image, cleaned)

        def html(match: re.Match[str]) -> str:
            report.html += 1
            return ""

        cleaned = _HTML.sub(html, cleaned)

        def link(match: re.Match[str]) -> str:
            if match.group(2).lower().startswith(("http://", "https://")):
                return match.group(0)
            report.links += 1  # javascript:, data:, mailto:, relative: none belong in an answer
            return match.group(1)

        cleaned = _LINK.sub(link, cleaned)
        if self._redactor is not None:
            cleaned, report.redactions = self._redactor.redact(cleaned)
        return cleaned.strip(), report
