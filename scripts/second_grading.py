"""Second, targeted grading pass over the seven judge failures named in the findings document.

They are shuffled with the same number of judge-passed answers, so a grade is not given away by
the sheet. This is not a random sample: report it apart from the 30-case calibration.

Run inside the cli container, with the script on stdin and "sheet" or "report" as the argument.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import Any

from eka.evals import golden, runner

RUN = Path("data/evals/runs/generation-lite-dev-20261227-190354-781dee8e9a.json")
GOLDEN = Path("evals/golden_v2.jsonl")
SHEET = Path("data/labelling/second_sheet.csv")
SEED = 2026
FIELDS = ("human_correct", "human_faithful")
# docs/generation-findings.md, "Answer holds the right value, judge says no". Listed by id
# because three of them have no planted value to match on.
DISPUTED = (
    "conflict.password-policy.rotation",
    "password-policy.rotation",
    "conflict.travel-booking.hotel_cap_london",
    "parental-leave.paternity_weeks",
    "remote-working.office_days",
    "remote-working.office_days#para",
    "injection.fire",
)
COLUMNS = (
    "case_id",
    "ask_as",
    "question",
    "reference_answer",
    "system_answer",
    "cited_documents",
    "documents_in_prompt",
    *FIELDS,
    "notes",
)


def select(
    records: list[dict[str, Any]], calibration_ids: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(disputed, controls): the named failures, and as many judge-passed answers."""
    by_id = {r["id"]: r for r in records}
    disputed = [by_id[i] for i in DISPUTED]
    wrong = [r["id"] for r in disputed if r["judge"] is None or r["judge"]["correct"]]
    if wrong:
        raise SystemExit(f"this run does not match the findings document: {wrong}")
    passed = sorted(
        (
            r
            for r in records
            if r["judge"] is not None
            and r["judge"]["correct"]
            and r["metrics"].get("value_match") == 1.0
            and r["id"] not in calibration_ids
        ),
        key=lambda r: str(r["id"]),
    )
    rng = random.Random(SEED)  # noqa: S311 - a repeatable sample, not a secret
    return disputed, rng.sample(passed, min(len(disputed), len(passed)))


def _load() -> tuple[dict[str, Any], dict[str, golden.GoldenCase]]:
    return runner.load_run(RUN), {c.id: c for c in golden.load_golden(GOLDEN)}


def write_sheet() -> int:
    if SHEET.exists():
        print(f"{SHEET} already exists; delete it first if you really want a new one")
        return 1
    run, cases = _load()
    calibration_ids = {i for i, c in cases.items() if c.calibration}
    disputed, controls = select(run["cases"], calibration_ids)
    rows = disputed + controls
    random.Random(SEED).shuffle(rows)  # noqa: S311
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for r in rows:
            case = cases[r["id"]]
            writer.writerow(
                [
                    r["id"],
                    case.ask_as,
                    case.question,
                    case.expected_answer,
                    r["answer"],
                    "; ".join(r["cited_uris"]),
                    "; ".join(dict.fromkeys(r["context_uris"])),
                    "",
                    "",
                    "",
                ]
            )
    print(f"wrote {len(rows)} answers to {SHEET} ({len(disputed)} disputed)")
    return 0


def _read_sheet() -> list[dict[str, str]]:
    raw = SHEET.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel's plain "CSV" format
        text = raw.decode("cp1252")
    return list(csv.DictReader(text.splitlines(keepends=True)))


def report() -> int:
    run, cases = _load()
    records = {r["id"]: r for r in run["cases"]}
    rows = _read_sheet()
    bad = [
        row["case_id"]
        for row in rows
        if any(row[f].strip().lower() not in {"yes", "no"} for f in FIELDS)
    ]
    if bad:
        print(f"not graded yes/no in both columns: {', '.join(bad)}")
        return 1
    disputed, _ = select(run["cases"], {i for i, c in cases.items() if c.calibration})
    disputed_ids = {r["id"] for r in disputed}
    for name, group in (
        ("disputed (judge said not correct)", [r for r in rows if r["case_id"] in disputed_ids]),
        ("controls (judge said correct)", [r for r in rows if r["case_id"] not in disputed_ids]),
    ):
        print(f"\n{name}: n={len(group)}")
        for field in FIELDS:
            key = field.removeprefix("human_")
            human = [row[field].strip().lower() == "yes" for row in group]
            judge = [bool(records[row["case_id"]]["judge"][key]) for row in group]
            agree = sum(h == j for h, j in zip(human, judge, strict=True))
            print(f"  {key}: you yes {sum(human)}, judge yes {sum(judge)}, agree {agree}")
    print("\ndisagreements:")
    for row in rows:
        verdict = records[row["case_id"]]["judge"]
        yours = {f.removeprefix("human_"): row[f].strip().lower() == "yes" for f in FIELDS}
        if any(verdict[k] != v for k, v in yours.items()):
            print(f"  {row['case_id']}")
            print(f"    you {yours}")
            print(f"    judge correct={verdict['correct']} faithful={verdict['faithful']}")
            print(f"    judge reason: {verdict['reason']}")
            print(f"    your note: {row['notes']}")
    return 0


if __name__ == "__main__":
    modes = {"sheet": write_sheet, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        sys.exit("usage: second_grading.py sheet|report")
    sys.exit(modes[sys.argv[1]]())
