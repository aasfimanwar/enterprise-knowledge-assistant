from __future__ import annotations

import json
from pathlib import Path

import pytest

from eka.cli import main

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "synthetic"
GOLDEN = ROOT / "evals" / "golden_v1.jsonl"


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
    code = main(
        ["eval", "gate", *base(data_dir, tmp_path), "--thresholds", str(missing), "--limit", "30"]
    )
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
