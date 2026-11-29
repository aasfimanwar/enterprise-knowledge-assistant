from __future__ import annotations

import hashlib
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from eka.corpus.public import fetch_all, load_manifest

REPO = Path(__file__).resolve().parents[2]
PDF = b"%PDF-1.4 fake content"


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, n: int = -1) -> bytes:
        return self._data if n < 0 else self._data[:n]


def manifest(tmp_path: Path, slugs: list[str]) -> Path:
    lines = ["documents:"] + [
        f'  - {{slug: {s}, title: "Doc {s}", url: "https://example.test/{s}.pdf", licence: "test"}}'
        for s in slugs
    ]
    path = tmp_path / "manifest.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def opener_for(mapping: dict[str, Any]) -> Any:
    def opener(request: Any) -> FakeResponse:
        value = mapping[request.full_url.rsplit("/", 1)[1].removesuffix(".pdf")]
        if isinstance(value, Exception):
            raise value
        return FakeResponse(value)

    return opener


def test_repository_manifest_is_wellformed() -> None:
    docs = load_manifest(REPO / "corpus" / "public" / "manifest.yaml")
    assert 20 <= len(docs) <= 30
    assert len({d["slug"] for d in docs}) == len(docs)
    assert all(d["url"].startswith("https://") and d["url"].endswith(".pdf") for d in docs)
    series = {d["series_id"] for d in docs if d.get("series_id")}
    assert series == {"nist/sp-800-61"}


def test_fetch_pins_hashes_then_uses_cache_and_flags_upstream_changes(tmp_path: Path) -> None:
    m = manifest(tmp_path, ["a", "b"])
    dest, lock = tmp_path / "data", tmp_path / "lock.json"
    sleeps: list[float] = []
    first = fetch_all(
        m, dest, lock, opener=opener_for({"a": PDF, "b": PDF + b"2"}), sleep=sleeps.append
    )
    assert [r.status for r in first] == ["ok", "ok"] and sleeps == [1.0]
    pinned = json.loads(lock.read_text(encoding="utf-8"))
    assert pinned["a"]["sha256"] == hashlib.sha256(PDF).hexdigest()
    second = fetch_all(m, dest, lock, opener=opener_for({}), sleep=sleeps.append)
    assert [r.status for r in second] == ["cached", "cached"]
    (dest / "a.pdf").unlink()
    third = fetch_all(
        m, dest, lock, opener=opener_for({"a": PDF + b"CHANGED"}), sleep=sleeps.append
    )
    assert third[0].status == "changed-upstream" and not (dest / "a.pdf").exists()


def test_fetch_reports_errors_and_non_pdf_responses(tmp_path: Path) -> None:
    m = manifest(tmp_path, ["a", "b", "c"])
    results = fetch_all(
        m,
        tmp_path / "d",
        tmp_path / "l.json",
        opener=opener_for(
            {"a": urllib.error.URLError("boom"), "b": b"<html>not a pdf</html>", "c": PDF}
        ),
        sleep=lambda _: None,
    )
    assert [(r.slug, r.status) for r in results] == [("a", "error"), ("b", "error"), ("c", "ok")]
    assert "not a PDF" in results[1].detail


def test_only_filter_and_local_manifest_grants_public_access(tmp_path: Path) -> None:
    m = manifest(tmp_path, ["a", "b"])
    fetch_all(
        m,
        tmp_path / "d",
        tmp_path / "l.json",
        only={"b"},
        opener=opener_for({"b": PDF}),
        sleep=lambda _: None,
    )
    lines = (tmp_path / "d" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    assert [e["path"] for e in entries] == ["b.pdf"]
    assert entries[0]["acl"] == ["*"] and entries[0]["sensitivity"] == "public"


def test_duplicate_slugs_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(manifest(tmp_path, ["a", "a"]))
