from __future__ import annotations

import json
from pathlib import Path

import pytest

from eka.cli import build_parser, main
from eka.corpus.generate import generate_corpus


def run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(args)
    return code, capsys.readouterr().out


def test_full_cli_flow_with_the_offline_embedder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    n = len(generate_corpus().files)
    corpus, data = tmp_path / "corpus", tmp_path / "data"
    code, out = run(["corpus", "generate", "--out", str(corpus)], capsys)
    assert code == 0 and f"{n} documents" in out
    assert run(["corpus", "verify", "--dir", str(corpus)], capsys) == (0, "ok\n")
    code, out = run(
        ["ingest", "--profile", "hashing", "--data-dir", str(data), "--corpus", str(corpus)], capsys
    )
    assert code == 0 and "failed=0" in out and "index" in out
    code, out = run(["status", "--profile", "hashing", "--data-dir", str(data)], capsys)
    assert code == 0 and f"documents_active: {n}" in out and "dlq: 0" in out
    base = [
        "query",
        "How many days of annual leave do UK employees get?",
        "--profile",
        "hashing",
        "--data-dir",
        str(data),
        "--directory",
        str(corpus / "principals.json"),
    ]
    code, out = run([*base, "--as", "bob"], capsys)
    assert code == 0 and "annual-leave" in out
    code, out = run([*base, "--as", "gina"], capsys)
    assert code == 0 and "annual-leave" not in out  # contractors are not in all-staff
    code, out = run([*base, "--as", "anonymous"], capsys)
    assert code == 0 and "0 result(s)" in out
    second = run(
        ["ingest", "--profile", "hashing", "--data-dir", str(data), "--corpus", str(corpus)], capsys
    )[1]
    assert "added=0" in second and f"unchanged={n}" in second


def test_query_without_an_index_or_with_an_unknown_user_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["query", "x", "--profile", "hashing", "--data-dir", str(tmp_path)]) == 2
    corpus, data = tmp_path / "c", tmp_path / "d"
    main(["corpus", "generate", "--out", str(corpus)])
    main(["ingest", "--profile", "hashing", "--data-dir", str(data), "--corpus", str(corpus)])
    capsys.readouterr()
    code = main(
        [
            "query",
            "x",
            "--as",
            "nobody",
            "--profile",
            "hashing",
            "--data-dir",
            str(data),
            "--directory",
            str(corpus / "principals.json"),
        ]
    )
    assert code == 2
    assert "unknown user" in capsys.readouterr().err


def test_corpus_verify_fails_on_tampering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["corpus", "generate", "--out", str(tmp_path)])
    first = next(
        json.loads(line)["path"]
        for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    )
    (tmp_path / first).write_bytes(b"changed")
    capsys.readouterr()
    code, out = run(["corpus", "verify", "--dir", str(tmp_path)], capsys)
    assert code == 1 and "hash mismatch" in out


def test_calibration_sheet_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["corpus", "generate", "--out", str(tmp_path / "c")])
    code, out = run(
        [
            "corpus",
            "calibration-sheet",
            "--truth",
            str(tmp_path / "ground_truth"),
            "--out",
            str(tmp_path / "lab"),
        ],
        capsys,
    )
    assert code == 0 and "30 cases" in out
    assert (tmp_path / "lab" / "calibration_sheet.csv").exists()


def test_doctor_prints_a_line_per_check(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(["doctor", "--data-dir", str(tmp_path), "--corpus", str(tmp_path / "none")])
    out = capsys.readouterr().out
    assert code in (0, 1) and "sqlite_fts5" in out and "python" in out


def test_profile_and_strategy_choices_are_validated() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["ingest", "--profile", "huge"])
    with pytest.raises(SystemExit):
        parser.parse_args(["ingest", "--chunk-strategy", "nope"])
    ns = parser.parse_args(["ingest", "--chunk-strategy", "parent_child", "--max-words", "100"])
    assert ns.chunk_strategy == "parent_child" and ns.max_words == 100
