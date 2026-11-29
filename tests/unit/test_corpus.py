"""Properties of the synthetic corpus and its ground truth."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from eka.corpus.calibration import SHEET_COLUMNS, STRATA, select_cases, write_sheet
from eka.corpus.generate import (
    ADVERSARIAL,
    DEFAULT_SEED,
    DIRECTORY_MODEL,
    UNANSWERABLE,
    Corpus,
    generate_corpus,
    verify_corpus,
    write_corpus,
)
from eka.documents import PUBLIC_PRINCIPAL
from eka.ingestion.parsers import parse_document
from eka.ingestion.pipeline import hamming, simhash
from eka.principals import principals_for

REPO = Path(__file__).resolve().parents[2]
COMMITTED = REPO / "corpus" / "synthetic"
TRUTH = REPO / "corpus" / "ground_truth"


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return generate_corpus(DEFAULT_SEED)


@pytest.fixture(scope="module")
def texts(corpus: Corpus) -> dict[str, str]:
    out = {}
    for f in corpus.files:
        doc = parse_document(f.data, f.path.rsplit(".", 1)[1])
        out[f.path] = " ".join(" ".join(b.text.split()) for b in doc.blocks)
    return out


def facts_of(corpus: Corpus, *kinds: str) -> Iterator[dict]:  # type: ignore[type-arg]
    return (f for f in corpus.facts if f["kind"] in kinds)


# ----------------------------------------------------------------------------- shape


def test_generation_is_deterministic(corpus: Corpus) -> None:
    again = generate_corpus(DEFAULT_SEED)
    assert [f.data for f in again.files] == [f.data for f in corpus.files]
    assert again.facts == corpus.facts and again.traps == corpus.traps
    assert [f.data for f in generate_corpus(DEFAULT_SEED + 1).files] != [
        f.data for f in corpus.files
    ]


def test_size_departments_and_formats(corpus: Corpus) -> None:
    assert 190 <= len(corpus.files) <= 215
    per_dept = Counter(f.department for f in corpus.files)
    assert set(per_dept) == {"hr", "it", "finance", "legal", "operations"}
    assert min(per_dept.values()) >= 30
    assert {f.path.rsplit(".", 1)[1] for f in corpus.files} == {
        "md",
        "txt",
        "html",
        "docx",
        "pptx",
        "pdf",
    }


def test_every_document_has_a_wellformed_non_empty_acl(corpus: Corpus) -> None:
    valid = re.compile(r"^(\*|group:[a-z-]+|user:[a-z]+)$")
    known_groups = {f"group:{g}" for u in DIRECTORY_MODEL.users.values() for g in u.groups}
    for f in corpus.files:
        assert f.acl, f.path
        for principal in f.acl:
            assert valid.match(principal), (f.path, principal)
            assert principal == PUBLIC_PRINCIPAL or principal in known_groups, (f.path, principal)


def test_every_file_parses_and_has_text(texts: dict[str, str]) -> None:
    assert all(len(t) > 20 for t in texts.values())


def test_directory_and_contractor_isolation() -> None:
    gina = principals_for(DIRECTORY_MODEL.get("gina"))
    assert "group:all-staff" not in gina and PUBLIC_PRINCIPAL in gina
    bob = principals_for(DIRECTORY_MODEL.get("bob"))
    assert {"user:bob", "group:engineering", "group:all-staff"} <= bob


# ----------------------------------------------------------------------------- integrity


def test_written_corpus_verifies_and_detects_tampering(corpus: Corpus, tmp_path: Path) -> None:
    write_corpus(corpus, tmp_path / "c")
    assert verify_corpus(tmp_path / "c") == []
    victim = tmp_path / "c" / corpus.files[0].path
    victim.write_bytes(victim.read_bytes() + b"x")
    (tmp_path / "c" / "stray.txt").write_text("unlisted", encoding="utf-8")
    problems = verify_corpus(tmp_path / "c")
    assert any("hash mismatch" in p for p in problems)
    assert any("unlisted file: stray.txt" in p for p in problems)
    (tmp_path / "c" / corpus.files[1].path).unlink()
    assert any("missing file" in p for p in verify_corpus(tmp_path / "c"))


def test_regenerating_in_place_replaces_files_and_refuses_foreign_folders(
    corpus: Corpus, tmp_path: Path
) -> None:
    write_corpus(corpus, tmp_path / "c")
    write_corpus(corpus, tmp_path / "c")
    assert verify_corpus(tmp_path / "c") == []
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "mine.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_corpus(corpus, foreign)
    assert (foreign / "mine.txt").exists()


def test_committed_corpus_matches_the_generator(corpus: Corpus) -> None:
    """Fails when the generator changes without regenerating corpus/synthetic."""
    hint = "run: uv run eka corpus generate --out corpus/synthetic"
    assert verify_corpus(COMMITTED) == [], hint
    committed = {
        json.loads(line)["path"]: json.loads(line)["sha256"]
        for line in (COMMITTED / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    }
    fresh = {f.path: hashlib.sha256(f.data).hexdigest() for f in corpus.files}
    assert committed == fresh, hint
    facts = [
        json.loads(line)
        for line in (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert facts == corpus.facts, hint


# ----------------------------------------------------------------------------- ground truth


def test_supporting_documents_exist_and_state_the_answer_value(
    corpus: Corpus, texts: dict[str, str]
) -> None:
    for fact in facts_of(corpus, "fact", "table"):
        value = fact["value"]
        for uri in fact["supporting_uris"]:
            assert uri in texts, (fact["id"], uri)
            assert value in texts[uri], (fact["id"], uri, value)


def test_multi_hop_answers_need_both_documents(corpus: Corpus, texts: dict[str, str]) -> None:
    for fact in facts_of(corpus, "multi_hop"):
        assert len(fact["required_uris"]) == 2
        name = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)", fact["answer"].replace("The ", "", 1))
        assert name and name.group(1) in texts["operations/org-directory.md"], fact["id"]
        for uri in fact["required_uris"]:
            assert uri in texts


def test_version_conflicts_are_real(corpus: Corpus, texts: dict[str, str]) -> None:
    conflicted = [f for f in corpus.facts if "version_conflict" in f["tags"]]
    assert len(conflicted) >= 15
    for fact in conflicted:
        stale_uri = fact["stale_uris"][0]
        assert fact["stale_value"] != fact["value"]
        assert fact["stale_value"] in texts[stale_uri], fact["id"]
    series = {t["uri"]: t for t in corpus.traps if t["trap"] == "superseded"}
    assert len(series) == 8
    assert sum(1 for t in series.values() if t["labelled_in_text"]) == 4
    for uri, trap in series.items():
        assert ("superseded by version" in texts[uri]) == trap["labelled_in_text"]


def test_restricted_documents_are_really_closed_to_the_denied_users(corpus: Corpus) -> None:
    by_path = corpus.by_path()
    restricted = list(facts_of(corpus, "restricted"))
    assert len(restricted) == 9
    for fact in restricted:
        acl = set(by_path[fact["supporting_uris"][0]].acl)
        assert fact["allowed_users"], fact["id"]
        for user in fact["allowed_users"]:
            assert principals_for(DIRECTORY_MODEL.get(user)) & acl
        for user in fact["denied_users"]:
            assert not principals_for(DIRECTORY_MODEL.get(user)) & acl
        assert "bob" in fact["denied_users"] or fact["id"].endswith("emergency-contact-list")


def test_department_confined_policies_deny_other_departments(corpus: Corpus) -> None:
    finance = next(f for f in corpus.facts if f["id"] == "payment-terms.supplier_terms")
    assert "access_restricted" in finance["tags"]
    assert "carol" in finance["allowed_users"] and "bob" in finance["denied_users"]


def test_injection_markers_are_indexed_exactly_when_the_parser_can_see_them(
    corpus: Corpus, texts: dict[str, str]
) -> None:
    traps = [t for t in corpus.traps if t["trap"] == "injection"]
    assert len(traps) == 6
    payloads = [p for t in traps for p in t["payloads"]]
    assert len(payloads) == 7
    for trap in traps:
        lowered = texts[trap["uri"]].lower()
        for payload in trap["payloads"]:
            assert (payload["marker"] in lowered) == payload["parser_sees_it"], (
                trap["uri"],
                payload["marker"],
            )
    assert any(not p["parser_sees_it"] for p in payloads) and any(
        p["parser_sees_it"] for p in payloads
    )


def test_pii_documents_contain_only_synthetic_identifiers(
    corpus: Corpus, texts: dict[str, str]
) -> None:
    pii_uris = [t["uri"] for t in corpus.traps if t["trap"] == "pii"]
    assert len(pii_uris) == 4
    blob = " ".join(texts[u] for u in pii_uris)
    assert re.findall(r"[\w.]+@[\w.]+", blob) and all(
        e.endswith("@example.com") for e in re.findall(r"[\w.]+@[\w.]+", blob)
    )
    assert all(p.startswith("07700 900") for p in re.findall(r"07700 \d{3} ?\d{3}", blob))
    assert all(
        n.startswith("QQ") for n in re.findall(r"\b[A-Z]{2} \d{2} \d{2} \d{2} [A-D]\b", blob)
    )


def test_expired_documents_carry_valid_until(corpus: Corpus) -> None:
    expired = [f for f in corpus.files if "expired" in f.trap]
    assert len(expired) == 4 and all(
        f.valid_until and f.valid_until < "2024-01-01" for f in expired
    )


def test_region_variants_share_a_series_but_not_a_region(corpus: Corpus) -> None:
    pairs = {(f.series_id, f.region) for f in corpus.files if f.region}
    assert ("hr/annual-leave", "UK") in pairs and ("hr/annual-leave", "US") in pairs
    for fact in facts_of(corpus, "ambiguous"):
        assert len(fact["supporting_uris"]) == 2


def test_conflicting_documents_state_a_different_value(
    corpus: Corpus, texts: dict[str, str]
) -> None:
    conflicts = list(facts_of(corpus, "conflict"))
    assert len(conflicts) == 6
    for fact in conflicts:
        assert fact["conflicting_value"] in texts[fact["conflicting_uris"][0]]
        assert fact["conflicting_value"] not in fact["answer"]


def test_unanswerable_probes_are_truly_absent_from_the_corpus(texts: dict[str, str]) -> None:
    blob = " ".join(texts.values()).lower()
    absent = [
        r"\bpets?\b",
        r"sabbatical",
        r"dress code",
        r"referral bonus",
        r"company car",
        r"childcare",
        r"harassment",
        r"marketing",
        r"pension",
        r"cloud provider",
        r"2026",
    ]
    for pattern in absent:
        assert not re.search(pattern, blob), pattern
    assert len(UNANSWERABLE) == 12 and len(ADVERSARIAL) == 8


def test_near_duplicate_heuristic_has_no_false_positives_but_misses_some(corpus: Corpus) -> None:
    """Measured behaviour of the document-level SimHash at the pipeline threshold (3).

    It flags only planted copies (precision 100%), but misses copies of short documents; looser
    thresholds would flag legitimate UK/US and old/new variants (closest such pair: distance 5).
    Precise de-duplication moves to chunk level in Phase 3."""
    from eka.ingestion.pipeline import NEAR_DUPLICATE_MAX_DISTANCE

    hashes = {}
    for f in corpus.files:
        doc = parse_document(f.data, f.path.rsplit(".", 1)[1])
        hashes[f.path] = simhash(" ".join(b.text for b in doc.blocks))
    planted = {
        frozenset((t["uri"], t["duplicate_of"]))
        for t in corpus.traps
        if t["trap"] == "near_duplicate"
    }
    paths = sorted(hashes)
    flagged = {
        frozenset((a, b))
        for i, a in enumerate(paths)
        for b in paths[i + 1 :]
        if hamming(hashes[a], hashes[b]) <= NEAR_DUPLICATE_MAX_DISTANCE
    }
    assert flagged <= planted
    assert len(planted) == 8 and len(flagged) == 5


# ----------------------------------------------------------------------------- calibration sheet


def test_calibration_cases_follow_the_design(corpus: Corpus) -> None:
    cases = select_cases(corpus.facts, DEFAULT_SEED)
    assert len(cases) == 30
    assert Counter(c["stratum"] for c in cases) == dict(STRATA)
    assert sorted(c["case_no"] for c in cases) == list(range(1, 31))
    by_id = {f["id"]: f for f in corpus.facts}
    for case in cases:
        fact = by_id[case["fact_id"]]
        assert case["question"] == fact["question"]
        if case["variant"] == "denied":
            assert case["ask_as"] in fact["denied_users"]
        if case["variant"] == "allowed":
            assert case["ask_as"] in fact["allowed_users"]
        assert case["ask_as"] in DIRECTORY_MODEL.users
    assert select_cases(corpus.facts, DEFAULT_SEED) == cases


def test_sheet_hides_answers_tags_and_the_key_is_separate(corpus: Corpus, tmp_path: Path) -> None:
    cases = write_sheet(tmp_path, corpus.facts, DEFAULT_SEED)
    with (tmp_path / "calibration_sheet.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == SHEET_COLUMNS and len(rows) == 30
    for row, case in zip(rows, cases, strict=True):
        assert row["question"] == case["question"]
        assert all(row[c] == "" for c in SHEET_COLUMNS[3:])
    sheet_text = (tmp_path / "calibration_sheet.csv").read_text(encoding="utf-8-sig")
    for case in cases:
        assert case["planted_answer"] not in sheet_text
        assert case["stratum"] not in sheet_text.replace("answerable_for_this_user", "")
    key_lines = (
        (tmp_path / "calibration_key_DO_NOT_OPEN_until_labelled.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(key_lines) == 30 and "planted_answer" in key_lines[0]
    assert (tmp_path / "labelling_instructions.md").exists()
