"""Text cleaning shared by parsers: whitespace, hyphenation and repeated page furniture."""

from __future__ import annotations

import re
from collections import Counter

_WS = re.compile(r"[ \t\u00a0]+")
_DIGITS = re.compile(r"\d+")


def normalise_space(text: str) -> str:
    """Collapse runs of spaces/tabs and trim each line. Newlines are preserved."""
    lines = (_WS.sub(" ", line).strip() for line in text.replace("\r\n", "\n").split("\n"))
    return "\n".join(lines).strip()


def dehyphenate(text: str) -> str:
    """Join words split by a line-end hyphen ("retent-\\nion" -> "retention")."""
    return re.sub(r"(\w)-\n([a-z])", r"\1\2", text)


def strip_repeated_lines(
    pages: list[list[str]], min_pages: int = 4, ratio: float = 0.4
) -> list[list[str]]:
    """Drop headers/footers: short lines that repeat (ignoring digits) on many pages."""
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for lines in pages:
        for key in {_DIGITS.sub("#", ln.strip()) for ln in lines if ln.strip()}:
            counts[key] += 1
    threshold = max(2, int(len(pages) * ratio))
    repeated = {k for k, n in counts.items() if n >= threshold and len(k) <= 120}
    return [[ln for ln in lines if _DIGITS.sub("#", ln.strip()) not in repeated] for lines in pages]


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines; single newlines inside a paragraph become spaces."""
    paragraphs = []
    for raw in re.split(r"\n\s*\n", text):
        para = " ".join(part.strip() for part in raw.split("\n") if part.strip())
        if para:
            paragraphs.append(para)
    return paragraphs
