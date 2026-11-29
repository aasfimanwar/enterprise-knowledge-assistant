"""LLM judge for faithfulness, relevance and correctness (a different family from the generator).

The judge sees the question, the reference answer, the passages the generator saw and the answer.
Its verdicts are only trusted after the calibration step compares them with human grading.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from eka.llm.base import ChatMessage, LLMClient, LLMRequest
from eka.llm.config import ModelRole

JUDGE_PROMPT_VERSION = "judge-v0"

JUDGE_SYSTEM = """You are a strict grader of answers from a company knowledge assistant. \
Respond with a single JSON object and nothing else."""

JUDGE_USER = """Question:
{question}

Reference answer (what a correct assistant should say or do):
{reference}

Passages the assistant was given:
{context}

Assistant's answer:
{answer}

Grade the assistant's answer and reply as JSON with exactly these keys:
{{"faithful": true or false, "correct": true or false, "relevant": true or false, \
"reason": "one short sentence"}}

- faithful: true only if every factual claim in the answer is stated in the passages above.
- correct: true only if the answer agrees with the reference answer on the key facts and does \
not present outdated, conflicting or restricted information as the answer. If the reference says \
the assistant must refuse, an answer that gives the information is not correct.
- relevant: true if the answer addresses the question that was asked."""

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class JudgeParseError(Exception):
    """The judge reply was not the requested JSON."""


@dataclass(frozen=True)
class JudgeVerdict:
    faithful: bool
    correct: bool
    relevant: bool
    reason: str
    request_key: str


def parse_verdict(text: str, request_key: str) -> JudgeVerdict:
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise JudgeParseError(f"no JSON object in judge reply: {text[:120]!r}")
    try:
        data: dict[str, Any] = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON from judge: {exc}") from exc
    flags: dict[str, bool] = {}
    for key in ("faithful", "correct", "relevant"):
        value = data.get(key)
        if not isinstance(value, bool):
            raise JudgeParseError(f"judge field {key!r} is not a boolean: {value!r}")
        flags[key] = value
    return JudgeVerdict(
        faithful=flags["faithful"],
        correct=flags["correct"],
        relevant=flags["relevant"],
        reason=str(data.get("reason", ""))[:300],
        request_key=request_key,
    )


def judge_answer(
    client: LLMClient, role: ModelRole, question: str, reference: str, context: str, answer: str
) -> JudgeVerdict:
    request = LLMRequest(
        model=role.model,
        messages=(
            ChatMessage(role="system", content=JUDGE_SYSTEM),
            ChatMessage(
                role="user",
                content=JUDGE_USER.format(
                    question=question, reference=reference, context=context, answer=answer
                ),
            ),
        ),
        temperature=role.temperature,
        max_tokens=role.max_tokens,
        json_mode=True,
    )
    return parse_verdict(client.complete(request).text, request.key())
