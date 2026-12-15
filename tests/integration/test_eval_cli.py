from __future__ import annotations

import json
from pathlib import Path

import pytest

from eka.cli import main

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "synthetic"
GOLDEN = ROOT / "evals" / "golden_v2.jsonl"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = tmp_path_factory.mktemp("data")
    assert (
        main(["ingest", "--profile", "hashing", "--data-dir", str(data), "--corpus", str(CORPUS)])
        == 0
    )
    return data


def base(data: Path, runs: Path) -> list[str]:
    return [
        "--profile", "hashing", "--data-dir", str(data), "--corpus", str(CORPUS),
        "--golden", str(GOLDEN), "--runs-dir", str(runs),
    ]  # fmt: skip


def test_gate_passes_with_no_leaks_and_says_when_no_thresholds_exist(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-thresholds.json"
    # The committed refusal threshold belongs to the real embedder, not the stand-in used here.
    no_refusal = tmp_path / "no-refusal-threshold.json"
    code = main(
        ["eval", "gate", *base(data_dir, tmp_path), "--thresholds", str(missing),
         "--refusal-threshold", str(no_refusal), "--limit", "30"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    assert "no thresholds committed yet" in out
    assert len(list(tmp_path.glob("retrieval-hashing-dev-*.json"))) == 1


def test_the_test_split_needs_an_explicit_unlock(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["eval", "retrieval", *base(data_dir, tmp_path), "--split", "test"])
    assert code == 2
    assert "locked" in capsys.readouterr().err
    assert list(tmp_path.glob("*.json")) == []


def test_build_golden_is_reproducible_through_the_cli(tmp_path: Path) -> None:
    out = tmp_path / "g.jsonl"
    assert (
        main(
            [
                "eval",
                "build-golden",
                "--out",
                str(out),
                "--truth",
                str(ROOT / "corpus" / "ground_truth"),
            ]
        )
        == 0
    )
    assert out.read_bytes() == GOLDEN.read_bytes()


def test_generation_in_replay_mode_with_an_empty_cassette_fails_with_exit_3(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "eval", "generation", *base(data_dir, tmp_path),
            "--cassette", str(tmp_path / "empty.jsonl"), "--limit", "3",
        ]
    )  # fmt: skip
    assert code == 3
    assert "re-record required" in capsys.readouterr().err


def test_record_mode_without_a_key_stops_before_any_call(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EKA_GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("EKA_GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(SystemExit, match="EKA_GEMINI_API_KEY"):
        main(["eval", "generation", *base(data_dir, tmp_path), "--mode", "record", "--limit", "2"])


def test_results_entry_prints_without_touching_the_file(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["eval", "retrieval", *base(data_dir, tmp_path), "--limit", "20"])
    run_file = next(tmp_path.glob("retrieval-*.json"))
    capsys.readouterr()
    assert main(["eval", "results-entry", str(run_file)]) == 0
    assert "Git SHA" in capsys.readouterr().out
    results = tmp_path / "RESULTS.md"
    results.write_text("## LITE runs\n\nNo runs yet.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stand-in"):
        main(["eval", "results-entry", str(run_file), "--append", "--results", str(results)])
    assert json.loads(run_file.read_text(encoding="utf-8"))["reportable"] is False


def test_ablate_runs_each_configuration_and_compares_it_with_the_first(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "eval", "ablate", "--profile", "hashing", "--data-dir", str(data_dir),
        "--corpus", str(CORPUS), "--golden", str(GOLDEN), "--runs-dir", str(tmp_path),
        "--configs", "dense,bm25,hybrid",
    ]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    for name in ("dense", "bm25", "hybrid"):
        assert f"ran {name}:" in out
    assert "baseline = dense" in out and "recall@5" in out and "p95 ms" in out
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("retrieval-*.json")]
    assert sorted(r["ablation_config"] for r in runs) == ["bm25", "dense", "hybrid"]
    assert len({r["system"]["retriever"] for r in runs}) == 3
    bm25 = next(r for r in runs if r["ablation_config"] == "bm25")
    assert "keyword_search" in bm25["latency_ms"]
    hybrid = next(r for r in runs if r["ablation_config"] == "hybrid")
    assert {"dense_embed", "bm25_keyword_search", "fuse"} <= set(hybrid["latency_ms"])
    assert hybrid["system"]["rrf_k"] == 60 and hybrid["system"]["candidate_pool"] == 30


def test_ablate_rejects_unknown_configurations(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["eval", "ablate", *base(data_dir, tmp_path)[:-2], "--configs", "dense,magic"])
    assert code == 2
    assert "unknown configuration" in capsys.readouterr().err


def test_ablation_results_cannot_enter_results_md_from_a_stand_in_embedder(
    data_dir: Path, tmp_path: Path
) -> None:
    results = tmp_path / "RESULTS.md"
    results.write_text("## LITE runs\n\nNo runs yet.\n", encoding="utf-8")
    argv = [
        "eval", "ablate", "--profile", "hashing", "--data-dir", str(data_dir),
        "--corpus", str(CORPUS), "--golden", str(GOLDEN), "--runs-dir", str(tmp_path),
        "--configs", "dense", "--append-results", "--results", str(results),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="stand-in"):
        main(argv)
    assert "No runs yet." in results.read_text(encoding="utf-8")


def test_retrieval_run_records_the_chosen_retriever(data_dir: Path, tmp_path: Path) -> None:
    assert (
        main(
            ["eval", "retrieval", *base(data_dir, tmp_path), "--retriever", "bm25", "--limit", "20"]
        )
        == 0
    )
    run = json.loads(next(tmp_path.glob("retrieval-*.json")).read_text(encoding="utf-8"))
    assert run["system"]["retriever"] == "bm25-v1"


def test_query_command_accepts_every_retriever(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("dense", "bm25", "hybrid"):
        code = main(
            ["query", "How many days of annual leave do UK employees get?", "--as", "bob",
             "--profile", "hashing", "--data-dir", str(data_dir),
             "--directory", str(CORPUS / "principals.json"), "--retriever", name]
        )  # fmt: skip
        assert code == 0, name
    assert "result(s)" in capsys.readouterr().out


def test_failures_command_lists_the_cases_a_metric_fails_in_every_run(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for retriever in ("dense", "bm25"):
        main(["eval", "retrieval", *base(data_dir, tmp_path), "--retriever", retriever])
    runs = sorted(str(p) for p in tmp_path.glob("retrieval-*.json"))
    capsys.readouterr()
    assert main(["eval", "failures", *runs, "--metric", "recall@5", "--golden", str(GOLDEN)]) == 0
    out = capsys.readouterr().out
    assert "fail recall@5 in every one of 2 run(s)" in out
    assert (
        main(
            [
                "eval",
                "failures",
                *runs,
                "--metric",
                "distractor@5",
                "--any",
                "--golden",
                str(GOLDEN),
            ]
        )
        == 0
    )
    assert "any of 2 run(s)" in capsys.readouterr().out


def test_strata_command_prints_one_row_per_stratum(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for retriever in ("dense", "hybrid"):
        main(["eval", "retrieval", *base(data_dir, tmp_path), "--retriever", retriever])
    runs = sorted(str(p) for p in tmp_path.glob("retrieval-*.json"))
    capsys.readouterr()
    assert main(["eval", "strata", *runs, "--metric", "recall@5"]) == 0
    out = capsys.readouterr().out
    assert "recall@5 by stratum" in out and "paraphrase" in out and "answerable" in out
    assert "dense-v1" in out and "hybrid-v1" in out


def _reportable_run_file(data_dir: Path, tmp_path: Path) -> Path:
    main(["eval", "retrieval", *base(data_dir, tmp_path), "--retriever", "hybrid"])
    path = next(tmp_path.glob("retrieval-*.json"))
    run = json.loads(path.read_text(encoding="utf-8"))
    run["reportable"] = True  # pretend this was a LITE run: only the plumbing is under test
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def test_calibrate_refusal_writes_a_threshold_bound_to_the_embedder_and_golden_set(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_file = _reportable_run_file(data_dir, tmp_path)
    out = tmp_path / "refusal_threshold.json"
    capsys.readouterr()
    code = main(
        ["eval", "calibrate-refusal", str(run_file), "--golden", str(GOLDEN), "--out", str(out)]
    )
    text = capsys.readouterr().out
    assert code == 0 and "over-refusal on" in text and "correct refusal on" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    run = json.loads(run_file.read_text(encoding="utf-8"))
    assert saved["embedder_model"] == run["system"]["embedder"]
    assert saved["golden_version"] == run["golden"]["version"] and saved["n_answerable"] > 50


def test_calibrate_refusal_refuses_a_stand_in_embedder(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["eval", "retrieval", *base(data_dir, tmp_path), "--limit", "30"])
    run_file = next(tmp_path.glob("retrieval-*.json"))
    code = main(["eval", "calibrate-refusal", str(run_file), "--golden", str(GOLDEN),
                 "--out", str(tmp_path / "t.json")])  # fmt: skip
    assert code == 2 and "stand-in" in capsys.readouterr().err
    assert not (tmp_path / "t.json").exists()


def test_the_gate_fails_when_the_refusal_threshold_belongs_to_another_embedder(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_file = _reportable_run_file(data_dir, tmp_path / "a")
    stale = tmp_path / "stale.json"
    main(["eval", "calibrate-refusal", str(run_file), "--golden", str(GOLDEN), "--out", str(stale)])
    data = json.loads(stale.read_text(encoding="utf-8"))
    data["embedder_model"] = "some-other-model"
    stale.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    gate_args = [
        "eval", "gate", *base(data_dir, tmp_path / "b"),
        "--thresholds", str(tmp_path / "none.json"),
        "--refusal-threshold", str(stale), "--limit", "30",
    ]  # fmt: skip
    code = main(gate_args)
    out = capsys.readouterr().out
    assert code == 1 and "recalibrate" in out and "GATE FAIL" in out
