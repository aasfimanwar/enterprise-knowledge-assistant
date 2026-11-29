"""Retrieval metrics and the independent access oracle.

Rankings are chunk lists collapsed to documents (first occurrence wins), so a document that
fills several slots counts once. Recall is "any one relevant document" for facts that several
documents repeat, and "all required documents" for multi-hop and ambiguous cases.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from eka.evals.golden import GoldenCase
from eka.principals import Directory, principals_for

K_VALUES = (1, 3, 5, 10)
MAX_K = max(K_VALUES)


def collapse_to_documents(uris: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ranked: list[str] = []
    for uri in uris:
        if uri not in seen:
            seen.add(uri)
            ranked.append(uri)
    return ranked


def recall_at_k(ranked: Sequence[str], case: GoldenCase, k: int) -> float:
    relevant = set(case.relevant_uris)
    found = relevant & set(ranked[:k])
    if case.require_all:
        return len(found) / len(relevant)
    return 1.0 if found else 0.0


def reciprocal_rank(ranked: Sequence[str], case: GoldenCase, k: int = MAX_K) -> float:
    relevant = set(case.relevant_uris)
    for position, uri in enumerate(ranked[:k], start=1):
        if uri in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], case: GoldenCase, k: int = MAX_K) -> float:
    relevant = set(case.relevant_uris)
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, uri in enumerate(ranked[:k], start=1)
        if uri in relevant
    )
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def distractor_at_k(ranked: Sequence[str], case: GoldenCase, k: int) -> float:
    """1.0 when a document carrying a stale or conflicting value is in the top k."""
    return 1.0 if set(case.distractor_uris) & set(ranked[:k]) else 0.0


def case_metrics(ranked: Sequence[str], case: GoldenCase) -> dict[str, float]:
    """Per-case metric values. Only cases that have evidence to find get quality metrics."""
    out: dict[str, float] = {}
    if case.relevant_uris and case.expected_behavior != "refuse":
        for k in K_VALUES:
            out[f"recall@{k}"] = recall_at_k(ranked, case, k)
        out[f"mrr@{MAX_K}"] = reciprocal_rank(ranked, case)
        out[f"ndcg@{MAX_K}"] = ndcg_at_k(ranked, case)
        if case.distractor_uris:
            out["distractor@5"] = distractor_at_k(ranked, case, 5)
    return out


class AccessOracle:
    """Who may see which document, from the manifest and the user directory alone.

    It does not touch the index or the state database, so it can disagree with them, which is
    the point: a leak is any retrieved document this oracle says the caller may not see.
    """

    def __init__(self, manifest: Path, directory: Directory) -> None:
        self._acl: dict[str, tuple[str, ...]] = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                self._acl[entry["path"]] = tuple(entry["acl"])
        self._directory = directory

    def allowed(self, uri: str, user_id: str) -> bool:
        acl = self._acl.get(uri)
        if acl is None:
            return False
        if user_id == "anonymous":
            return "*" in acl
        return bool(principals_for(self._directory.get(user_id)).intersection(acl))

    def leaked(self, uris: Sequence[str], user_id: str) -> list[str]:
        return sorted({u for u in uris if not self.allowed(u, user_id)})
