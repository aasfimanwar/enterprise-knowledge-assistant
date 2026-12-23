"""Finding and replacing personal data in text.

Pattern-based and deliberately narrow: it catches the kinds of value that have a fixed shape. It
does NOT find names or addresses (that needs a language model, which has its own failure modes),
and it does not read landline numbers, which are usually company numbers. See ADR-028.
"""

from __future__ import annotations

import re
from collections import Counter

from eka.security.policy import RedactionPolicy

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
# Mobile numbers only (07... or +44 7...): a landline in a document is usually a company number.
_PHONE = re.compile(
    r"(?<![\w+])(?:\+44[\s\-]?\(?0?\)?[\s\-]?7\d{3}|\(?07\d{3}\)?)[\s\-]?\d{3}[\s\-]?\d{3}(?!\d)"
)
_NI = re.compile(r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])")
_DATE = (
    r"(?:\d{1,2}[/.\-]\d{1,2}[/.\-](?:\d{4}|\d{2})|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\s+\d{4})"
)
_LABELLED_DOB = re.compile(
    rf"(?i)\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|born(?:\s+on)?)\b[\s:|\-]*({_DATE})"
)
_BARE_BIRTH_YEAR_DATE = re.compile(
    r"\b(?:\d{1,2}[/.\-]\d{1,2}[/.\-](19[2-9]\d|200\d|201[0-2])|(19[2-9]\d|200\d|201[0-2])-\d{2}-\d{2})\b"
)


def marker(kind: str) -> str:
    return f"[REDACTED:{kind}]"


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return total % 10 == 0


def _iban_ok(value: str) -> bool:
    compact = value.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(c, 36)) for c in rearranged)
    return int(number) % 97 == 1


class Redactor:
    def __init__(self, policy: RedactionPolicy) -> None:
        self._kinds = set(policy.kinds)
        self._domains = {d.lower() for d in policy.company_domains}
        self._roles = {r.lower() for r in policy.role_mailboxes}

    def _keep_email(self, address: str) -> bool:
        local, _, domain = address.rpartition("@")
        return domain.lower() in self._domains and local.lower() in self._roles

    def redact(self, text: str) -> tuple[str, Counter[str]]:
        found: Counter[str] = Counter()
        return "\n".join(self._line(line, found) for line in text.split("\n")), found

    def _line(self, line: str, found: Counter[str]) -> str:
        if not line.strip():
            return line
        before = sum(found.values())
        if "iban" in self._kinds:
            line = _IBAN.sub(lambda m: self._if(m, "iban", _iban_ok(m.group(0)), found), line)
        if "card" in self._kinds:
            line = _CARD.sub(
                lambda m: self._if(m, "card", _luhn(re.sub(r"\D", "", m.group(0))), found), line
            )
        if "national_insurance" in self._kinds:
            line = _NI.sub(lambda m: self._if(m, "national_insurance", True, found), line)
        if "email" in self._kinds:
            line = _EMAIL.sub(
                lambda m: self._if(m, "email", not self._keep_email(m.group(0)), found), line
            )
        if "phone" in self._kinds:
            line = _PHONE.sub(lambda m: self._if(m, "phone", True, found), line)
        if "date_of_birth" in self._kinds:
            line = _LABELLED_DOB.sub(
                lambda m: m.group(0).replace(m.group(1), self._count(found, "date_of_birth")), line
            )
            # A table row that holds other personal data is a person's record; a plausible birth
            # date on it is that person's birth date even when no column says so on the same line.
            if sum(found.values()) > before:
                line = _BARE_BIRTH_YEAR_DATE.sub(
                    lambda m: self._count(found, "date_of_birth"), line
                )
        return line

    @staticmethod
    def _count(found: Counter[str], kind: str) -> str:
        found[kind] += 1
        return marker(kind)

    def _if(self, m: re.Match[str], kind: str, condition: bool, found: Counter[str]) -> str:
        return self._count(found, kind) if condition else m.group(0)
