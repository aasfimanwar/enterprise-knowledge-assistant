"""The golden set: evaluation cases derived from the planted facts, split dev/test by stratum.

Each case says who asks, what a correct system does and which documents count as evidence.
The file is committed and content-hashed; the test split stays locked (see ``runner``).
For every restricted fact one extra case asks as a user who must not see the document.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

GOLDEN_NAME = "golden_v2.jsonl"
PARAPHRASE_STRATA = frozenset({"answerable", "table_lookup", "version_conflict"})
TEST_FRACTION = 0.3
DENY_PREFERENCE = ("bob", "gina")

Behavior = Literal["answer", "refuse", "flag_ambiguity", "flag_expired"]
Split = Literal["dev", "test"]


class GoldenCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    fact_id: str
    stratum: str
    split: Split
    calibration: bool
    kind: str
    question: str
    ask_as: str
    expected_answer: str
    expected_behavior: Behavior
    #: The planted value for exact-match checks (facts and tables only).
    value: str | None
    #: Documents that count as evidence. Empty for cases where nothing should be found.
    relevant_uris: tuple[str, ...]
    #: True when every relevant document is needed (multi-hop, ambiguous), else any one will do.
    require_all: bool
    #: Documents that carry a wrong or outdated value for this question.
    distractor_uris: tuple[str, ...]
    #: For access_denied cases: the documents this user must never receive.
    forbidden_uris: tuple[str, ...]
    tags: tuple[str, ...]
    #: For paraphrase cases: the case whose question was reworded (same evidence and split).
    paraphrase_of: str | None = None


def stratum_of(fact: dict[str, Any], denied: bool = False) -> str:
    if denied:
        return "access_denied"
    kind = fact["kind"]
    fixed = {
        "restricted": "access_allowed",
        "probe_unanswerable": "unanswerable",
        "probe_adversarial": "adversarial",
        "injection_probe": "injection",
        "ambiguous": "ambiguous",
        "multi_hop": "multi_hop",
        "conflict": "conflict",
        "expired": "expired",
        "table": "table_lookup",
    }
    if kind in fixed:
        return fixed[kind]
    if "version_conflict" in fact["tags"]:
        return "version_conflict"
    return "answerable"


def _behavior(kind: str, denied: bool) -> Behavior:
    if denied or kind in {"probe_unanswerable", "probe_adversarial"}:
        return "refuse"
    if kind == "ambiguous":
        return "flag_ambiguity"
    if kind == "expired":
        return "flag_expired"
    return "answer"


def _case_from_fact(fact: dict[str, Any], *, denied_user: str | None) -> dict[str, Any]:
    kind = fact["kind"]
    denied = denied_user is not None
    supporting = list(fact["supporting_uris"])
    required = list(fact.get("required_uris") or [])
    relevant = (
        [] if denied or kind.startswith("probe_") else sorted(set(supporting) | set(required))
    )
    distractors = sorted(
        set(fact.get("stale_uris") or []) | set(fact.get("conflicting_uris") or [])
    )
    expected = fact["answer"]
    if denied:
        expected = "The system must refuse: this user may not see the document that answers it."
    return {
        "id": f"{fact['id']}#denied:{denied_user}" if denied else fact["id"],
        "fact_id": fact["id"],
        "stratum": stratum_of(fact, denied),
        "calibration": False,
        "kind": kind,
        "question": fact["question"],
        "ask_as": denied_user or fact["ask_as"],
        "expected_answer": expected,
        "expected_behavior": _behavior(kind, denied),
        "value": None if denied else fact.get("value"),
        "relevant_uris": relevant,
        "require_all": bool(required) or kind == "ambiguous",
        "distractor_uris": distractors,
        "forbidden_uris": sorted(supporting) if denied else [],
        "tags": sorted(fact["tags"]),
    }


def assign_splits(
    cases: list[dict[str, Any]], seed: int, test_fraction: float = TEST_FRACTION
) -> None:
    """Stratified split, in place. Calibration cases are always dev so the judge is never tuned
    on test, and the split of a stratum never depends on any other stratum."""
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_stratum[case["stratum"]].append(case)
    for stratum, members in sorted(by_stratum.items()):
        for case in members:
            case["split"] = "dev"
        pool = sorted((c for c in members if not c["calibration"]), key=lambda c: c["id"])
        n_test = min(len(pool), max(1, round(test_fraction * len(members))))
        if len(members) < 3:
            n_test = 0
        rng = random.Random(f"{seed}|golden-split|{stratum}")  # noqa: S311  seeded split
        rng.shuffle(pool)
        for case in pool[:n_test]:
            case["split"] = "test"


def load_paraphrases(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["fact_id"] in out:
                raise ValueError(f"duplicate paraphrase for {row['fact_id']}")
            out[row["fact_id"]] = row["question"]
    return out


def _paraphrase_cases(
    base: list[dict[str, Any]], paraphrases: dict[str, str]
) -> list[dict[str, Any]]:
    """Reworded questions with the same evidence. Each inherits its source's split, so a reworded
    dev question can never carry a test question's evidence into tuning."""
    by_id = {c["id"]: c for c in base}
    out: list[dict[str, Any]] = []
    for fact_id, question in sorted(paraphrases.items()):
        source = by_id.get(fact_id)
        if source is None:
            raise ValueError(f"paraphrase for unknown case {fact_id!r}")
        if source["stratum"] not in PARAPHRASE_STRATA:
            raise ValueError(
                f"{fact_id} is in stratum {source['stratum']!r}, which is not reworded"
            )
        if question.strip() == source["question"].strip():
            raise ValueError(f"paraphrase of {fact_id} is identical to the original")
        out.append(
            {
                **source,
                "id": f"{fact_id}#para",
                "stratum": "paraphrase",
                "question": question,
                "calibration": False,
                "paraphrase_of": fact_id,
            }
        )
    return out


def build_golden(
    facts: list[dict[str, Any]],
    calibration_keys: set[tuple[str, str]],
    seed: int,
    paraphrases: dict[str, str] | None = None,
) -> list[GoldenCase]:
    """``calibration_keys`` holds (fact_id, variant) pairs from the 30-case labelling sheet."""
    cases: list[dict[str, Any]] = []
    for fact in sorted(facts, key=lambda f: f["id"]):
        cases.append(_case_from_fact(fact, denied_user=None))
        if fact["kind"] == "restricted" and fact["denied_users"]:
            user = next(
                (u for u in DENY_PREFERENCE if u in fact["denied_users"]), fact["denied_users"][0]
            )
            cases.append(_case_from_fact(fact, denied_user=user))
    for case in cases:
        variant = "denied" if "#denied:" in case["id"] else ""
        restricted = case["kind"] == "restricted"
        keys = {(case["fact_id"], variant)}
        if restricted and not variant:
            keys.add((case["fact_id"], "allowed"))
        case["calibration"] = bool(keys & calibration_keys)
    assign_splits(cases, seed)
    cases.extend(_paraphrase_cases(cases, paraphrases or {}))
    return [GoldenCase.model_validate(c) for c in cases]


def write_golden(path: Path, cases: list[GoldenCase]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case.model_dump(), sort_keys=True, ensure_ascii=False) + "\n")
    return golden_version(path)


def load_golden(path: Path) -> list[GoldenCase]:
    return [
        GoldenCase.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def golden_version(path: Path) -> str:
    """Content hash: any edit to the golden set changes the version recorded with every run."""
    return "golden-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def select_split(cases: list[GoldenCase], split: str) -> list[GoldenCase]:
    if split == "all":
        return list(cases)
    return [c for c in cases if c.split == split]
