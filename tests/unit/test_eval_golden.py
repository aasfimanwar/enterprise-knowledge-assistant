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
PARAPHRASES = ROOT / "evals" / "paraphrases.jsonl"
V1 = ROOT / "evals" / "golden_v1.jsonl"


@pytest.fixture(scope="module")
def facts() -> list[dict[str, Any]]:
    lines = (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def cases(facts: list[dict[str, Any]]) -> list[gold.GoldenCase]:
    keys = {(c["fact_id"], c["variant"]) for c in select_cases(facts, SEED)}
    return gold.build_golden(facts, keys, SEED, gold.load_paraphrases(PARAPHRASES))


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


# ---- paraphrase stratum (golden v2) ----------------------------------------------------------


def test_paraphrase_cases_keep_the_evidence_and_the_split_of_their_source(
    cases: list[gold.GoldenCase],
) -> None:
    by_id = {c.id: c for c in cases}
    para = [c for c in cases if c.stratum == "paraphrase"]
    assert len(para) == 56
    for case in para:
        source = by_id[case.paraphrase_of or ""]
        assert case.id == f"{source.id}#para"
        assert case.split == source.split and not case.calibration
        assert case.relevant_uris == source.relevant_uris and case.value == source.value
        assert case.distractor_uris == source.distractor_uris
        assert case.question != source.question
    assert sum(1 for c in para if c.split == "test") > 0


def test_paraphrases_are_real_rewordings_that_do_not_give_the_answer_away(
    facts: list[dict[str, Any]],
) -> None:
    import re

    stop = set(
        [
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "can",
            "do",
            "does",
            "for",
            "from",
            "how",
            "i",
            "if",
            "in",
            "is",
            "it",
            "its",
            "many",
            "much",
            "my",
            "of",
            "on",
            "or",
            "the",
            "to",
            "we",
            "what",
            "when",
            "which",
            "who",
            "will",
            "with",
            "you",
            "your",
            "after",
            "before",
            "once",
            "each",
        ]
    )

    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop}

    originals = {f["id"]: f for f in facts}
    for fact_id, question in gold.load_paraphrases(PARAPHRASES).items():
        original = originals[fact_id]
        a, b = words(original["question"]), words(question)
        assert len(a & b) / len(a | b) <= 0.4, (fact_id, question)
        value = original.get("value")
        if value:
            assert value.lower() not in question.lower(), fact_id


def test_the_builder_rejects_bad_paraphrases(facts: list[dict[str, Any]]) -> None:
    keys: set[tuple[str, str]] = set()
    with pytest.raises(ValueError, match="unknown case"):
        gold.build_golden(facts, keys, SEED, {"no.such.fact": "q?"})
    with pytest.raises(ValueError, match="not reworded"):
        gold.build_golden(facts, keys, SEED, {_first(facts, "multi_hop"): "q?"})
    original = next(f for f in facts if f["id"] == "annual-leave.leave_days")
    with pytest.raises(ValueError, match="identical"):
        gold.build_golden(facts, keys, SEED, {original["id"]: original["question"]})


def _first(facts: list[dict[str, Any]], kind: str) -> str:
    return str(next(f["id"] for f in facts if f["kind"] == kind))


def test_a_duplicate_paraphrase_row_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    row = json.dumps({"fact_id": "a", "question": "q"})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate paraphrase"):
        gold.load_paraphrases(path)


def test_golden_v1_is_kept_intact_and_v2_extends_it_without_moving_any_case(
    cases: list[gold.GoldenCase],
) -> None:
    assert gold.golden_version(V1) == "golden-6d228e6a96a7"  # the version every v1 run recorded
    v1 = {c.id: c for c in gold.load_golden(V1)}
    v2 = {c.id: c for c in cases}
    assert set(v1) < set(v2)
    for cid, old in v1.items():
        assert v2[cid].split == old.split and v2[cid].question == old.question
