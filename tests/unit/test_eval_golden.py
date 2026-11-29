from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from eka.corpus.calibration import select_cases
from eka.evals import golden as gold
from eka.evals.cli import GOLDEN_PATH
from eka.principals import load_directory

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "corpus" / "ground_truth"
CORPUS = ROOT / "corpus" / "synthetic"
SEED = 2025


@pytest.fixture(scope="module")
def facts() -> list[dict[str, Any]]:
    lines = (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def cases(facts: list[dict[str, Any]]) -> list[gold.GoldenCase]:
    keys = {(c["fact_id"], c["variant"]) for c in select_cases(facts, SEED)}
    return gold.build_golden(facts, keys, SEED)


def test_committed_golden_set_matches_the_builder(
    cases: list[gold.GoldenCase], tmp_path: Path
) -> None:
    fresh = tmp_path / "golden.jsonl"
    gold.write_golden(fresh, cases)
    committed = (ROOT / GOLDEN_PATH).read_bytes()
    assert fresh.read_bytes() == committed, "run: uv run eka eval build-golden"


def test_ids_are_unique_and_everything_it_names_exists(cases: list[gold.GoldenCase]) -> None:
    assert len({c.id for c in cases}) == len(cases)
    manifest = {
        json.loads(line)["path"]
        for line in (CORPUS / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    }
    users = set(load_directory(CORPUS / "principals.json").users)
    for case in cases:
        assert case.ask_as in users
        for uri in (*case.relevant_uris, *case.distractor_uris, *case.forbidden_uris):
            assert uri in manifest, (case.id, uri)


def test_denied_cases_forbid_the_document_and_expect_a_refusal(
    cases: list[gold.GoldenCase],
) -> None:
    denied = [c for c in cases if c.stratum == "access_denied"]
    assert len(denied) == 9
    for case in denied:
        assert case.forbidden_uris and not case.relevant_uris
        assert case.expected_behavior == "refuse"
        assert case.ask_as in {"bob", "gina"}


def test_split_is_stratified_about_seventy_thirty_and_protects_the_test_set(
    cases: list[gold.GoldenCase],
) -> None:
    test = [c for c in cases if c.split == "test"]
    assert 0.25 <= len(test) / len(cases) <= 0.40
    assert [c for c in cases if c.calibration and c.split == "test"] == []
    assert sum(1 for c in cases if c.calibration) == 30
    totals = Counter(c.stratum for c in cases)
    in_test = Counter(c.stratum for c in test)
    for stratum, total in totals.items():
        if total >= 3:
            assert in_test[stratum] >= 1, stratum


def test_split_is_deterministic_and_depends_on_the_seed(facts: list[dict[str, Any]]) -> None:
    keys = {(c["fact_id"], c["variant"]) for c in select_cases(facts, SEED)}
    a = gold.build_golden(facts, keys, SEED)
    b = gold.build_golden(facts, keys, SEED)
    c = gold.build_golden(facts, keys, SEED + 1)
    assert a == b
    assert [x.split for x in a] != [x.split for x in c]


def test_version_changes_with_content(cases: list[gold.GoldenCase], tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    v1 = gold.write_golden(path, cases)
    v2 = gold.write_golden(path, cases[:-1])
    assert v1.startswith("golden-") and v1 != v2
