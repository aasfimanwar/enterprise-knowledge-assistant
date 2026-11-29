from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from eka import doctor
from eka.doctor import FAIL, OK, WARN, check_fts5, check_import, run_doctor


def test_fts5_and_bm25_work_here() -> None:
    assert check_fts5().status == OK


def test_missing_optional_module_is_a_warning_not_a_failure() -> None:
    assert check_import("definitely_not_installed_pkg", True).status == WARN
    assert check_import("definitely_not_installed_pkg", False).status == FAIL


def test_windows_application_control_block_is_recognised(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(name: str) -> object:
        raise OSError("[WinError 4551] An Application Control policy has blocked this file")

    monkeypatch.setattr(importlib, "import_module", blocked)
    check = check_import("onnxruntime", True)
    assert check.status == FAIL and "blocked by the operating system" in check.detail


def test_other_import_failures_are_reported_with_their_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(name: str) -> object:
        raise ImportError("undefined symbol foo")

    monkeypatch.setattr(importlib, "import_module", broken)
    assert "ImportError" in check_import("numpy", True).detail


def test_run_doctor_reports_every_area(tmp_path: Path) -> None:
    names = {c.name for c in run_doctor(tmp_path / "data", tmp_path / "no-corpus")}
    assert {
        "python",
        "sqlite_fts5",
        "import numpy",
        "memory",
        "disk",
        "model cache",
        "corpus",
    } <= names


def test_corpus_check_detects_a_modified_file(tmp_path: Path) -> None:
    from eka.corpus.generate import generate_corpus, write_corpus

    corpus = generate_corpus()
    write_corpus(corpus, tmp_path / "c")
    assert doctor.check_corpus(tmp_path / "c").status == OK
    target = tmp_path / "c" / corpus.files[0].path
    target.write_bytes(target.read_bytes() + b"!")
    assert doctor.check_corpus(tmp_path / "c").status == FAIL
