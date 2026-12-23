"""Characters a person cannot see but a model can read."""

from __future__ import annotations

import unicodedata

#: Kept: ordinary whitespace that carries layout.
_KEEP = {"\n", "\t", "\r"}


def strip_invisible(text: str) -> str:
    """Remove control and format characters: zero-width spaces and joiners, bidirectional
    overrides, the Unicode 'tag' block (a way of hiding ASCII text), and stray control codes."""
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        if ch in _KEEP:
            out.append(ch)
        elif category in {"Cc", "Cf"} or 0xE0100 <= ord(ch) <= 0xE01EF:
            continue
        else:
            out.append(ch)
    return "".join(out)
