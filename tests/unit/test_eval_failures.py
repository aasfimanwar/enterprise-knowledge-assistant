from __future__ import annotations

from typing import Any

from eka.evals.failures import failing_ids, format_failures
from eka.evals.golden import GoldenCase
from tests.unit.test_eval_metrics import case


def run(label: str, metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "system": {"retriever": label},
        "cases": [
            {
                "id": cid,
                "metrics": m,
                "ranked_chunks": [{"uri": f"{cid}-{i}.md", "chunk_id": str(i)} for i in range(5)],
            }
            for cid, m in metrics.items()
        ],
    }


A = run("a", {"c1": {"recall@5": 0.0}, "c2": {"recall@5": 0.0}, "c3": {"recall@5": 1.0}, "c4": {}})
B = run("b", {"c1": {"recall@5": 0.0}, "c2": {"recall@5": 1.0}, "c3": {"recall@5": 1.0}, "c4": {}})


def test_intersection_is_the_default_and_any_gives_the_union() -> None:
    assert failing_ids([A, B], "recall@5") == ["c1"]
    assert failing_ids([A, B], "recall@5", require_all=False) == ["c1", "c2"]
    assert failing_ids([A], "recall@5") == ["c1", "c2"]
    assert failing_ids([], "recall@5") == []


def test_cases_a_run_did_not_score_are_ignored_and_distractors_invert() -> None:
    assert "c4" not in failing_ids([A, B], "recall@5", require_all=False)
    r = run("a", {"x": {"distractor@5": 1.0}, "y": {"distractor@5": 0.0}})
    assert failing_ids([r], "distractor@5") == ["x"]


def test_report_shows_the_question_the_evidence_and_what_each_run_found() -> None:
    golden: dict[str, GoldenCase] = {
        "c1": case(
            id="c1", question="What is X?", relevant_uris=("e.md",), distractor_uris=("old.md",)
        )
    }
    text = format_failures([A, B], ["c1"], golden, "recall@5")
    assert "every one of 2 run(s)" in text
    assert "question: What is X?" in text and "evidence: e.md" in text
    assert "wrong or outdated: old.md" in text
    assert "a: recall@5=0.0" in text and "b: recall@5=0.0" in text
    assert text.count("c1-0.md; c1-1.md; c1-2.md") == 2


def test_strata_table_puts_runs_side_by_side() -> None:
    from eka.evals.failures import format_strata

    def r(label: str, a: float, b: float | None) -> dict[str, Any]:
        paraphrase: dict[str, Any] = {"cases": 56, "means": {} if b is None else {"recall@5": b}}
        return {
            "system": {"retriever": label},
            "by_stratum": {
                "answerable": {"cases": 69, "means": {"recall@5": a}},
                "paraphrase": paraphrase,
            },
        }

    text = format_strata([r("dense-v1", 0.9, 0.8), r("bm25-v1", 0.95, None)], "recall@5")
    lines = text.splitlines()
    assert "dense-v1" in lines[1] and "bm25-v1" in lines[1]
    assert lines[2].startswith("answerable") and "0.900" in lines[2] and "0.950" in lines[2]
    assert lines[3].startswith("paraphrase") and "0.800" in lines[3] and "-" in lines[3]
    assert "69" in lines[2] and "56" in lines[3]


def test_a_missing_run_file_gives_a_clear_message_not_a_traceback(tmp_path: Any) -> None:
    import pytest

    from eka.evals.runner import load_run

    with pytest.raises(SystemExit, match="cannot read run file"):
        load_run(tmp_path / "nope.json")
    with pytest.raises(SystemExit, match="placeholders"):
        load_run(tmp_path / "<dense>.json")
