"""Adds context the first search misses, before an answer is written (ADR-030).

Two gaps showed up in the recorded answers. A "who" question found the role in a policy but never
the person, who is listed in the org directory. A question whose answer differs by region found one
region's policy only. Each gap is one more search with the caller's own principals, so this cannot
show anyone a document they may not read. Ranking and the retrieval metrics are unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from eka.retrieval.baseline import RetrievedChunk

LIMIT = 5  # the number of passages the answerer reads
SEARCH_DEPTH = 10
MAX_EXTRA = 2
DIRECTORY_STEM = "org-directory"
DIRECTORY_QUERY = "Who's who: Role | Name | Department"
US_SUFFIX = " (US)"
# Titles of the pages that restate a policy.
_DERIVED = re.compile(r"^Reminder: |: frequently asked questions$|: quick reference$| at a glance$")

_WHO = re.compile(r"\b(?:who|whom|whose)\b", re.IGNORECASE)
_NAMES_A_REGION = re.compile(r"\b(?:UK|US|USA|United Kingdom|United States)\b")


def _lists_the_names(chunk: RetrievedChunk) -> bool:
    """The directory's table. Its introduction is a separate chunk that names nobody."""
    return chunk.uri.rsplit("/", 1)[-1].startswith(DIRECTORY_STEM) and " | " in chunk.text


def expand_context(
    retriever: Any,
    question: str,
    principals: Any,
    chunks: Sequence[RetrievedChunk],
) -> list[RetrievedChunk]:
    """The passages to answer from: the best ranked, with up to two of the last ones replaced."""
    top = list(chunks[:LIMIT])
    if not top:
        return top
    extra: list[RetrievedChunk] = []

    def search(query: str) -> list[RetrievedChunk]:
        found: list[RetrievedChunk] = retriever.retrieve(query, principals, SEARCH_DEPTH).chunks
        return found

    if _WHO.search(question) and not any(_lists_the_names(c) for c in top):
        extra += [c for c in search(DIRECTORY_QUERY) if _lists_the_names(c)][:1]

    if not _NAMES_A_REGION.search(question):
        titles = {c.title for c in top}
        for name in dict.fromkeys(_DERIVED.sub("", c.title) for c in top):
            if len(extra) >= MAX_EXTRA:
                break
            is_us = name.endswith(US_SUFFIX)
            other = name.removesuffix(US_SUFFIX) if is_us else name + US_SUFFIX
            if other in titles:
                continue
            match = [c for c in search(other) if c.title == other][:1]
            extra += match
            titles.update(c.title for c in match)

    if not extra:
        return top
    return top[: LIMIT - len(extra)] + extra
