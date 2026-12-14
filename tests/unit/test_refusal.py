from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eka.evals.refusal import calibrate, choose_threshold
from eka.generation.threshold import ThresholdError, load_threshold
from tests.unit.test_eval_metrics import case


def test_the_threshold_is_the_largest_value_that_keeps_over_refusal_within_target() -> None:
    answerable = [i / 100 for i in range(1, 101)]  # 0.01 .. 1.00
    choice = choose_threshold(answerable, [0.0, 0.02, 0.5, 0.9], max_over_refusal=0.05)
    assert choice.threshold == pytest.approx(0.06)  # five answerable cases fall below it
    assert choice.over_refusal == pytest.approx(0.05)
    assert choice.correct_refusal == pytest.approx(0.5)  # 0.0 and 0.02 are caught, 0.5 and 0.9 not


def test_a_zero_target_refuses_nothing_that_is_answerable_and_ties_are_handled() -> None:
    choice = choose_threshold([0.3, 0.3, 0.3, 0.8], [0.1], max_over_refusal=0.0)
    assert choice.threshold == 0.3 and choice.over_refusal == 0.0
    assert choice.correct_refusal == 1.0


def test_no_should_refuse_cases_gives_no_correct_refusal_rate_and_no_answerable_is_an_error() -> (
    None
):
    assert choose_threshold([0.5, 0.6], []).correct_refusal is None
    with pytest.raises(ValueError, match="no answerable"):
        choose_threshold([], [0.1])


def run(**over: Any) -> dict[str, Any]:
    cases = []
    for i in range(40):
        cases.append({"id": f"a{i}", "evidence_score": 0.5 + i / 100})
    for i in range(10):
        cases.append({"id": f"r{i}", "evidence_score": 0.2 + i / 50})
    cases.append({"id": "none", "evidence_score": None})
    base: dict[str, Any] = {
        "run_id": "retrieval-lite-dev-x",
        "git_sha": "abc123",
        "profile": "lite",
        "reportable": True,
        "system": {
            "embedder": "BAAI/bge-small-en-v1.5",
            "embedding_dim": 384,
            "retriever": "hybrid-v1",
        },
        "golden": {"version": "golden-1", "split": "dev", "cases": 51},
        "cases": cases,
    }
    base.update(over)
    return base


def golden() -> dict[str, Any]:
    out = {f"a{i}": case(id=f"a{i}", stratum="answerable") for i in range(40)}
    out.update(
        {
            f"r{i}": case(
                id=f"r{i}",
                stratum="unanswerable" if i < 6 else "adversarial",
                expected_behavior="refuse",
                relevant_uris=(),
            )
            for i in range(10)
        }
    )
    return out


def test_calibration_records_what_it_was_calibrated_on_and_the_cost_of_the_choice() -> None:
    t = calibrate(run(), golden(), max_over_refusal=0.05)
    assert t.n_answerable == 40 and t.n_refuse == 10  # the case with no score is skipped
    assert t.threshold == pytest.approx(0.52)  # floor(0.05 * 40) = 2 answerable cases below it
    assert (t.embedder_model, t.embedding_dim, t.golden_version) == (
        "BAAI/bge-small-en-v1.5",
        384,
        "golden-1",
    )
    assert t.over_refusal["mean"] == pytest.approx(0.05) and t.over_refusal["n"] == 40
    assert t.correct_refusal["n"] == 10 and 0 < t.correct_refusal["mean"] <= 1
    assert t.by_stratum["unanswerable"]["cases"] == 6
    assert t.by_stratum["answerable"]["refused_before_model"] == 2
    assert t.retriever == "hybrid-v1" and t.from_run == "retrieval-lite-dev-x"


def test_a_stand_in_embedder_or_the_test_split_cannot_be_calibrated() -> None:
    with pytest.raises(ValueError, match="stand-in"):
        calibrate(run(reportable=False), golden())
    with pytest.raises(ValueError, match="dev split"):
        calibrate(run(golden={"version": "g", "split": "test", "cases": 1}), golden())


def test_a_run_without_evidence_scores_says_how_to_get_them() -> None:
    bare = run(cases=[{"id": "a0"}, {"id": "a1", "evidence_score": None}])
    with pytest.raises(ValueError, match="no evidence scores"):
        calibrate(bare, golden())


def test_the_saved_threshold_only_loads_for_the_embedder_it_was_calibrated_for(
    tmp_path: Path,
) -> None:
    path = tmp_path / "refusal_threshold.json"
    path.write_text(calibrate(run(), golden()).model_dump_json(), encoding="utf-8")
    loaded = load_threshold(path, embedder_model="BAAI/bge-small-en-v1.5", embedding_dim=384)
    assert loaded.threshold == pytest.approx(0.52)
    with pytest.raises(ThresholdError, match="calibrated for"):
        load_threshold(path, embedder_model="other-model", embedding_dim=384)
    with pytest.raises(ThresholdError, match="calibrated for"):
        load_threshold(path, embedder_model="BAAI/bge-small-en-v1.5", embedding_dim=768)


def test_a_missing_or_broken_threshold_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ThresholdError, match="calibrate-refusal"):
        load_threshold(tmp_path / "none.json", embedder_model="m", embedding_dim=1)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ThresholdError, match="not valid JSON"):
        load_threshold(bad, embedder_model="m", embedding_dim=1)
    assert json.loads(json.dumps({"ok": 1})) == {"ok": 1}
