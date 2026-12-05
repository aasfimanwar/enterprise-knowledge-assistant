"""BM25 keyword retrieval over the SQLite FTS5 index, with access filtering inside the SQL."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from eka.documents import PUBLIC_PRINCIPAL
from eka.ingestion.state import KeywordIndexUnavailableError, StateDb
from eka.principals import acl_allows
from eka.retrieval.baseline import RetrievalResult, chunk_from_payload

log = logging.getLogger(__name__)

# Function words only. Domain words stay: in policy text "leave" or "notice" carry the question.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_TOKEN = re.compile(r"\w+")


def fts_query(text: str) -> str:
    """An FTS5 MATCH expression: every non-stopword term quoted, joined with OR.

    Quoting makes any user text safe (no operators, no column filters); OR plus BM25 weighting
    lets rare terms dominate. If the question is all stopwords, all terms are used.
    """
    tokens = _TOKEN.findall(text.lower())
    terms = [t for t in tokens if t not in STOPWORDS] or tokens
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


class Bm25Retriever:
    def __init__(self, state: StateDb) -> None:
        self.state = state
        if not state.keyword_enabled:
            raise KeywordIndexUnavailableError("this SQLite build has no FTS5")
        if state.keyword_count() == 0 and state.counts()["chunks"] > 0:
            raise KeywordIndexUnavailableError(
                "the keyword index is empty but the index has chunks (it predates keyword "
                "search); run `eka ingest` again for this profile to build it"
            )

    def describe(self) -> dict[str, Any]:
        return {
            "retriever": "bm25-v1",
            "bm25_tokenizer": "fts5 porter unicode61",
            "bm25_query": "OR of non-stopword terms",
        }

    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult:
        if PUBLIC_PRINCIPAL not in principals:
            raise ValueError("principals must include the public principal '*'")
        t0 = time.perf_counter()
        hits = self.state.keyword_search(
            fts_query(query), principals, top_k, current_only, departments
        )
        result = RetrievalResult(chunks=[])
        for hit in hits:
            # The SQL already filtered on the same ACL; this is the independent re-check.
            if not acl_allows(hit.acl, principals):
                log.error("ACL re-check rejected keyword chunk %s", hit.chunk_id)
                result.acl_dropped += 1
                result.dropped_chunk_ids.append(hit.chunk_id)
                continue
            result.chunks.append(chunk_from_payload(hit.chunk_id, hit.score, hit.payload))
        result.timings_ms = {"keyword_search": (time.perf_counter() - t0) * 1000}
        return result
