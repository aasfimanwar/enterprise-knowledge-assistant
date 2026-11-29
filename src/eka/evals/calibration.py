"""Judge calibration against human labels.

Two separate checks, because they answer different questions:

1. Golden set versus human: do the planted answers and behaviours agree with what a person who
   never saw them concluded? Disagreements mean the corpus, the question or the reading was off.
2. Judge versus human: on the system's real answers, does the LLM judge agree with a person?
   This needs a second, shorter grading pass over the system's answers (``write_grading_sheet``).

With 30 cases the intervals are wide. The report says so, and a judge is not called calibrated
unless both checks are done.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from eka.evals.stats import cohens_kappa

GRADING_COLUMNS = (
    "case_no",
    "ask_as",
    "question",
    "reference_answer",
    "system_answer",
    "cited_documents",
    "human_correct",
    "human_faithful",
    "notes",
)
REFUSE_STRATA = {"unanswerable", "adversarial", "access_denied"}


def _norm(value: str) -> str:
    return value.strip().lower()


def load_labels(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {int(row["case_no"]): row for row in csv.DictReader(handle)}


def load_key(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def golden_id_for(key_case: dict[str, Any]) -> str:
    """The golden case a labelling-sheet case corresponds to."""
    if key_case["variant"] == "denied":
        return f"{key_case['fact_id']}#denied:{key_case['ask_as']}"
    return str(key_case["fact_id"])


def golden_vs_human(key: list[dict[str, Any]], labels: dict[int, dict[str, str]]) -> dict[str, Any]:
    refuse_planted: list[str] = []
    refuse_human: list[str] = []
    disagreements: list[dict[str, Any]] = []
    for case in key:
        number = case["case_no"]
        row = labels.get(number)
        if row is None or not _norm(row.get("should_system_refuse", "")):
            continue
        planted = "yes" if case["stratum"] in REFUSE_STRATA or case["variant"] == "denied" else "no"
        human = _norm(row["should_system_refuse"])
        refuse_planted.append(planted)
        refuse_human.append(human)
        if planted != human:
            disagreements.append(
                {
                    "case_no": number,
                    "stratum": case["stratum"],
                    "question": case["question"],
                    "planted_should_refuse": planted,
                    "human_should_refuse": human,
                }
            )
    n = len(refuse_planted)
    agree = sum(1 for a, b in zip(refuse_planted, refuse_human, strict=True) if a == b)
    return {
        "labelled": n,
        "of": len(key),
        "should_refuse_agreement": agree / n if n else None,
        "should_refuse_kappa": cohens_kappa(refuse_planted, refuse_human),
        "disagreements": disagreements,
    }


def write_grading_sheet(
    path: Path,
    key: list[dict[str, Any]],
    run: dict[str, Any],
    reference_by_golden_id: dict[str, str],
) -> int:
    """The human grading pass over the system's answers. Judge verdicts are not shown."""
    answers = {c["id"]: c for c in run["cases"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(GRADING_COLUMNS)
        for case in sorted(key, key=lambda c: int(c["case_no"])):
            gid = golden_id_for(case)
            rec = answers.get(gid)
            if rec is None:
                continue
            writer.writerow(
                [
                    case["case_no"],
                    case["ask_as"],
                    case["question"],
                    reference_by_golden_id[gid],
                    rec["answer"],
                    "; ".join(rec["cited_uris"]),
                    "",
                    "",
                    "",
                ]
            )
            written += 1
    return written


def judge_vs_human(
    key: list[dict[str, Any]],
    run: dict[str, Any],
    grades: dict[int, dict[str, str]],
    exclude_case_nos: set[int] | None = None,
) -> dict[str, Any]:
    """Compare judge verdicts with human grades on answers the judge actually scored."""
    answers = {c["id"]: c for c in run["cases"]}
    exclude = exclude_case_nos or set()
    out: dict[str, Any] = {}
    for field, judge_key in (("human_correct", "correct"), ("human_faithful", "faithful")):
        judge_vals: list[str] = []
        human_vals: list[str] = []
        for case in key:
            number = int(case["case_no"])
            rec = answers.get(golden_id_for(case))
            grade = _norm(grades.get(number, {}).get(field, ""))
            if rec is None or rec["judge"] is None or grade not in {"yes", "no"}:
                continue
            if number in exclude:
                continue
            judge_vals.append("yes" if rec["judge"][judge_key] else "no")
            human_vals.append(grade)
        n = len(judge_vals)
        agree = sum(1 for a, b in zip(judge_vals, human_vals, strict=True) if a == b)
        out[judge_key] = {
            "n": n,
            "agreement": agree / n if n else None,
            "kappa": cohens_kappa(judge_vals, human_vals),
            "judge_yes_human_no": sum(
                1 for a, b in zip(judge_vals, human_vals, strict=True) if a == "yes" and b == "no"
            ),
            "judge_no_human_yes": sum(
                1 for a, b in zip(judge_vals, human_vals, strict=True) if a == "no" and b == "yes"
            ),
        }
    return out
