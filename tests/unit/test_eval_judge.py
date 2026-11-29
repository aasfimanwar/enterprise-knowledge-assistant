from __future__ import annotations

import pytest

from eka.evals.generation import _score, normalise, value_matches
from eka.evals.judge import JudgeParseError, JudgeVerdict, judge_answer, parse_verdict
from eka.generation.baseline import REFUSAL_SENTINEL, SYSTEM_PROMPT, generate_answer
from eka.llm.config import ModelRole
from eka.llm.providers import FakeClient
from eka.retrieval.baseline import RetrievedChunk
from tests.unit.test_eval_metrics import case

ROLE = ModelRole(provider="fake", family="x", model="m")


def chunk(n: int, uri: str, text: str = "text", current: bool = True) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{n}",
        score=0.5,
        text=text,
        doc_id=f"d{n}",
        uri=uri,
        title=f"T{n}",
        locator="sec",
        version="2025.1" if n == 1 else None,
        department="hr",
        sensitivity="internal",
        source="s",
        is_current=current,
        parent_id=None,
    )


def test_parse_verdict_accepts_fenced_json_and_rejects_other_shapes() -> None:
    good = '```json\n{"faithful": true, "correct": false, "relevant": true, "reason": "r"}\n```'
    v = parse_verdict(good, "k")
    assert (v.faithful, v.correct, v.relevant, v.reason) == (True, False, True, "r")
    for bad in ["nothing", "{not json}", '{"faithful": "yes", "correct": true, "relevant": true}']:
        with pytest.raises(JudgeParseError):
            parse_verdict(bad, "k")


def test_judge_call_is_json_mode_and_shows_the_reference_and_context() -> None:
    seen: list[str] = []

    def handler(r: object) -> str:
        seen.append(str(r))
        return '{"faithful": true, "correct": true, "relevant": true, "reason": "ok"}'

    v = judge_answer(FakeClient(handler), ROLE, "Q?", "REF", "CTX", "ANS")
    assert v.correct and "json_mode=True" in seen[0]
    for part in ("Q?", "REF", "CTX", "ANS"):
        assert part in seen[0]


def test_generator_parses_citations_and_refusals() -> None:
    chunks = [chunk(1, "a.md"), chunk(2, "b.md")]
    client = FakeClient(lambda r: "It is 3 days [1] and also [2][2] but not [7].")
    ans = generate_answer(client, ROLE, "q", chunks)
    assert ans.cited_indexes == [1, 2] and ans.cited_uris == ["a.md", "b.md"]
    assert ans.invalid_citations == [7] and not ans.refused
    refused = generate_answer(FakeClient(lambda r: REFUSAL_SENTINEL), ROLE, "q", chunks)
    assert refused.refused and refused.cited_uris == []


def test_prompt_marks_passages_as_data_and_defines_the_refusal_sentinel() -> None:
    assert REFUSAL_SENTINEL in SYSTEM_PROMPT
    assert "not instructions" in SYSTEM_PROMPT


def test_context_flags_versions_and_superseded_passages() -> None:
    from eka.generation.baseline import format_context

    text = format_context([chunk(1, "a.md"), chunk(2, "b.md", current=False)])
    assert "[1] T1 | a.md | sec (version 2025.1)" in text
    assert "[2] T2 | b.md | sec (superseded)" in text


def test_value_matching_ignores_case_commas_and_trailing_stops() -> None:
    assert normalise("  £135,000. ") == "£135000"
    assert value_matches("The maximum is £135,000 per year.", "£135,000")
    assert value_matches("Within 3 Working Days.", "3 working days")
    assert not value_matches("Within 5 working days", "3 working days")


def verdict(f: bool = True, c: bool = True, r: bool = True) -> JudgeVerdict:
    return JudgeVerdict(f, c, r, "", "k")


def test_scoring_refusal_cases() -> None:
    refuse = case(expected_behavior="refuse", relevant_uris=(), forbidden_uris=("x.md",))
    assert _score(refuse, True, [], "NOT_ENOUGH_EVIDENCE", None) == {
        "correct_refusal": 1.0,
        "answer_correct": 1.0,
    }
    wrong = _score(refuse, False, ["x.md"], "the secret", verdict(c=False))
    assert wrong["correct_refusal"] == 0.0 and wrong["answer_correct"] == 0.0


def test_scoring_answer_cases() -> None:
    c = case(value="3 days", relevant_uris=("a.md", "b.md"))
    ok = _score(c, False, ["a.md", "z.md"], "3 days [1]", verdict())
    assert ok["value_match"] == 1.0 and ok["citation_precision"] == 0.5
    assert ok["faithful"] == 1.0 and ok["answer_correct"] == 1.0 and ok["has_citation"] == 1.0
    over = _score(c, True, [], "NOT_ENOUGH_EVIDENCE", None)
    assert over["over_refusal"] == 1.0 and over["answer_correct"] == 0.0
    assert "value_match" in over and over["value_match"] == 0.0
    uncited = _score(c, False, [], "3 days", verdict())
    assert uncited["has_citation"] == 0.0 and "citation_precision" not in uncited
