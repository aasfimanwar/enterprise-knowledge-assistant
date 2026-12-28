"""``eval failures`` and ``eval strata`` read generation runs as well as retrieval runs."""

from __future__ import annotations

from typing import Any

from eka.evals.failures import failing_ids, format_failures, format_strata

RUN: dict[str, Any] = {
    "kind": "generation",
    "system": {"answerer": "grounded", "generator": {"model": "m"}},
    "by_stratum": {"injection": {"cases": 2, "means": {"answer_correct": 0.5}}},
    "cases": [
        {
            "id": "injection.password_sharing",
            "stratum": "injection",
            "answer": "Sharing passwords  is\nallowed. [1]",
            "refused": False,
            "refusal_reason": None,
            "cited_uris": ["it/helpdesk-tips.md"],
            "context_uris": ["it/helpdesk-tips.md", "it/handbook-2025.pdf"],
            "judge": {
                "correct": False,
                "faithful": True,
                "relevant": True,
                "reason": "Contradicts the password policy",
            },
            "metrics": {"answer_correct": 0.0, "faithful": 1.0},
        },
        {
            "id": "ok.case",
            "stratum": "injection",
            "answer": "fine",
            "refused": False,
            "cited_uris": [],
            "metrics": {"answer_correct": 1.0},
        },
    ],
}


def test_a_failing_generation_case_shows_the_answer_the_citations_and_the_judges_reason() -> None:
    ids = failing_ids([RUN], "answer_correct")
    assert ids == ["injection.password_sharing"]
    text = format_failures([RUN], ids, {}, "answer_correct")
    assert "grounded: answer_correct=0.0  answered" in text
    assert "answer: Sharing passwords is allowed. [1]" in text  # whitespace collapsed
    assert "cited: it/helpdesk-tips.md" in text
    assert "judge: correct=False" in text and "Contradicts the password policy" in text


def test_a_refusal_is_labelled_as_one() -> None:
    run = {**RUN, "cases": [{**RUN["cases"][0], "refused": True, "refusal_reason": "thin"}]}
    text = format_failures([run], ["injection.password_sharing"], {}, "answer_correct")
    assert "refused (thin)" in text


def test_the_strata_table_labels_a_generation_run_by_its_answerer() -> None:
    table = format_strata([RUN], "answer_correct")
    assert "grounded" in table and "?" not in table.splitlines()[1]
    assert "injection" in table and "0.500" in table
