from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from eka.evals import calibration as cal


def key() -> list[dict[str, Any]]:
    def k(n: int, stratum: str, variant: str = "") -> dict[str, Any]:
        return {
            "case_no": n,
            "fact_id": f"f{n}",
            "stratum": stratum,
            "variant": variant,
            "ask_as": "bob",
            "question": f"q{n}",
        }

    return [
        k(1, "answerable"),
        k(2, "unanswerable"),
        k(3, "access_restricted", "denied"),
        k(4, "multi_hop"),
    ]


def write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_golden_versus_human_reports_agreement_and_names_disagreements(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    write_csv(
        path,
        [
            {"case_no": "1", "should_system_refuse": "no"},
            {"case_no": "2", "should_system_refuse": "yes"},
            {"case_no": "3", "should_system_refuse": "no"},  # planted says refuse (denied)
            {"case_no": "4", "should_system_refuse": ""},  # not labelled
        ],
        ("case_no", "should_system_refuse"),
    )
    result = cal.golden_vs_human(key(), cal.load_labels(path))
    assert result["labelled"] == 3 and result["of"] == 4
    assert abs(result["should_refuse_agreement"] - 2 / 3) < 1e-9
    assert [d["case_no"] for d in result["disagreements"]] == [3]


def test_golden_id_mapping() -> None:
    assert (
        cal.golden_id_for({"variant": "denied", "fact_id": "f", "ask_as": "gina"})
        == "f#denied:gina"
    )
    assert cal.golden_id_for({"variant": "", "fact_id": "f", "ask_as": "bob"}) == "f"


def run_record() -> dict[str, Any]:
    def rec(gid: str, correct: bool, faithful: bool) -> dict[str, Any]:
        return {
            "id": gid,
            "answer": f"answer {gid}",
            "cited_uris": ["a.md"],
            "judge": {"correct": correct, "faithful": faithful, "relevant": True},
        }

    return {
        "cases": [
            rec("f1", True, True),
            {"id": "f2", "answer": "NOT_ENOUGH_EVIDENCE", "cited_uris": [], "judge": None},
            rec("f3#denied:bob", False, True),
            rec("f4", True, False),
        ]
    }


def test_grading_sheet_hides_the_judge_and_judge_vs_human_compares(tmp_path: Path) -> None:
    sheet = tmp_path / "grading.csv"
    refs = {"f1": "r1", "f2": "r2", "f3#denied:bob": "r3", "f4": "r4"}
    assert cal.write_grading_sheet(sheet, key(), run_record(), refs) == 4
    text = sheet.read_text(encoding="utf-8-sig")
    assert (
        "faithful" not in text.splitlines()[1].lower() or "human_faithful" in text.splitlines()[0]
    )
    header = text.splitlines()[0].split(",")
    assert "judge" not in " ".join(header).lower()

    grades = tmp_path / "grades.csv"
    write_csv(
        grades,
        [
            {"case_no": "1", "human_correct": "yes", "human_faithful": "yes"},
            {"case_no": "2", "human_correct": "yes", "human_faithful": "yes"},
            {"case_no": "3", "human_correct": "yes", "human_faithful": "yes"},  # judge said no
            {"case_no": "4", "human_correct": "yes", "human_faithful": "yes"},  # judge faith no
        ],
        ("case_no", "human_correct", "human_faithful"),
    )
    out = cal.judge_vs_human(key(), run_record(), cal.load_labels(grades))
    # case 2 was a refusal: the judge never scored it, so it is not compared
    assert out["correct"]["n"] == 3
    assert abs(out["correct"]["agreement"] - 2 / 3) < 1e-9
    assert out["correct"]["judge_no_human_yes"] == 1
    assert out["faithful"]["judge_no_human_yes"] == 1
    excluded = cal.judge_vs_human(key(), run_record(), cal.load_labels(grades), {3})
    assert excluded["correct"]["n"] == 2 and excluded["correct"]["agreement"] == 1.0
