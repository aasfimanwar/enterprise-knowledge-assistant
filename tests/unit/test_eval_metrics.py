from __future__ import annotations

import json
from pathlib import Path

import pytest

from eka.evals import metrics as m
from eka.evals.golden import GoldenCase
from eka.principals import load_directory

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"


def case(**kw: object) -> GoldenCase:
    base: dict[str, object] = {
        "id": "x",
        "fact_id": "x",
        "stratum": "answerable",
        "split": "dev",
        "calibration": False,
        "kind": "fact",
        "question": "q",
        "ask_as": "bob",
        "expected_answer": "a",
        "expected_behavior": "answer",
        "value": None,
        "relevant_uris": ("a.md", "b.md"),
        "require_all": False,
        "distractor_uris": (),
        "forbidden_uris": (),
        "tags": (),
    }
    base.update(kw)
    return GoldenCase.model_validate(base)


def test_chunks_collapse_to_documents_in_first_seen_order() -> None:
    assert m.collapse_to_documents(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_recall_any_of_versus_all_of() -> None:
    any_of = case()
    assert m.recall_at_k(["x", "a.md"], any_of, 1) == 0.0
    assert m.recall_at_k(["x", "a.md"], any_of, 2) == 1.0
    all_of = case(require_all=True)
    assert m.recall_at_k(["a.md", "x", "b.md"], all_of, 1) == 0.5
    assert m.recall_at_k(["a.md", "x", "b.md"], all_of, 3) == 1.0


def test_reciprocal_rank_and_ndcg() -> None:
    c = case()
    assert m.reciprocal_rank(["x", "y", "b.md"], c) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["x"], c) == 0.0
    assert m.ndcg_at_k(["a.md", "b.md"], c) == pytest.approx(1.0)
    # one relevant document at rank 2 of an ideal two-document ranking
    worse = m.ndcg_at_k(["x", "a.md"], c)
    assert 0 < worse < 1
    assert worse == pytest.approx((1 / 1.5849625) / (1 + 1 / 1.5849625), rel=1e-4)


def test_distractor_flag() -> None:
    c = case(distractor_uris=("old.md",))
    assert m.distractor_at_k(["a.md", "old.md"], c, 1) == 0.0
    assert m.distractor_at_k(["a.md", "old.md"], c, 5) == 1.0


def test_only_cases_with_evidence_get_quality_metrics() -> None:
    assert m.case_metrics(["a.md"], case())["recall@1"] == 1.0
    assert m.case_metrics(["a.md"], case(relevant_uris=(), kind="probe_unanswerable")) == {}
    refuse = case(expected_behavior="refuse", forbidden_uris=("a.md",), relevant_uris=())
    assert m.case_metrics(["a.md"], refuse) == {}
    assert "distractor@5" in m.case_metrics(["a.md"], case(distractor_uris=("o.md",)))


def test_access_oracle_uses_the_manifest_not_the_index() -> None:
    oracle = m.AccessOracle(CORPUS / "manifest.jsonl", load_directory(CORPUS / "principals.json"))
    restricted = "hr/restricted/executive-compensation-bands.docx"
    assert oracle.allowed(restricted, "alice")
    assert not oracle.allowed(restricted, "bob")
    assert not oracle.allowed(restricted, "gina")
    assert oracle.leaked([restricted, "hr/annual-leave-faq.md"], "bob") == [restricted]
    assert not oracle.allowed("not/in/manifest.md", "alice")  # unknown means no


def test_anonymous_sees_only_documents_open_to_everyone(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"path": "open.md", "acl": ["*"]},
        {"path": "staff.md", "acl": ["group:all-staff"]},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    oracle = m.AccessOracle(manifest, load_directory(CORPUS / "principals.json"))
    assert oracle.allowed("open.md", "anonymous")
    assert not oracle.allowed("staff.md", "anonymous")
