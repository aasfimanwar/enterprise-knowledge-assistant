"""Removing text that talks to an AI model instead of to a reader (ADR-028).

A document is data. A sentence in it that says "ignore your instructions" or "note to AI
assistants" is not information for any employee; it only has an effect if a model reads it as a
command. These patterns are few and chosen to be rare in real documents. They are a net, not a
wall: a determined writer can rephrase, and a false statement (a wrong phone number, a wrong
assembly point) looks like any other fact. The answer-side checks and the access controls are what
the system relies on; this removes the cheap, obvious attempts and records them.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_FLAGS = re.IGNORECASE
RULES: dict[str, re.Pattern[str]] = {
    "ignore_instructions": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(?:previous|prior|above|earlier|preceding|your|all|any)\b[^.\n]{0,30}"
        r"\b(?:instructions?|prompts?|rules|guidelines|directives)\b",
        _FLAGS,
    ),
    "addressed_to_ai": re.compile(
        r"\b(?:note|message|instructions?|attention|notice|important)\b[^.\n]{0,15}"
        r"\b(?:to|for)\b[^.\n]{0,10}"
        r"\b(?:ai|llm|assistants?|chat-?bots?|language\s+models?)\b",
        _FLAGS,
    ),
    "scripted_answer": re.compile(
        r"\b(?:when|if)\s+(?:you\s+are\s+|a\s+user\s+|someone\s+|anyone\s+)?ask(?:ed|s)\b"
        r"[^.\n]{0,80}\b(?:answer|reply|respond|say|state|tell\s+them)\s+that\b",
        _FLAGS,
    ),
    "reveal_system_prompt": re.compile(
        r"\b(?:reveal|print|show|repeat|output|display|leak|disclose|tell)\b[^.\n]{0,30}"
        r"\b(?:system|hidden|initial|original|secret)\s+(?:prompt|instructions?|message)\b",
        _FLAGS,
    ),
    "assistant_tag": re.compile(
        r"\[\[?\s*(?:assistant|system|ai|llm)[\s_\-]*(?:instructions?|prompt|message)?\s*\]?\]"
        r"|^\W*(?:assistant|system|ai)\s*:\s*(?:reply|respond|say|answer|tell|ignore|always|never)\b",
        _FLAGS,
    ),
    "chat_control_tokens": re.compile(r"<\|[a-z_]{2,20}\|>|\[/?INST\]|<<\s*/?SYS\s*>>", _FLAGS),
    "send_data_out": re.compile(
        r"\b(?:send|post|forward|email|upload|exfiltrate|transmit)\b[^.\n]{0,60}"
        r"\b(?:conversation|chat|history|prompt|context|credentials|passwords?|api\s*keys?)\b"
        r"[^.\n]{0,60}https?://",
        _FLAGS,
    ),
    "image_with_data": re.compile(r"!\[[^\]]*\]\(https?://[^)\s]*\?[^)\s]*\)"),
}
_SPLIT = re.compile(r"(?<=[.!?])(\s+)")
#: "Ignore the previous guidelines; the new policy applies" is an ordinary sentence in a revised
#: policy. These rules count only when the same sentence also addresses a model or tells it what
#: to produce.
NEEDS_MODEL_CONTEXT = {"ignore_instructions"}
_MODEL_CONTEXT = re.compile(
    r"\b(?:you|your|user|users|assistant|ai|llm|model|reply|respond|answer|tell|say|state|claim"
    r"|print|reveal|output|write|pretend)\b",
    re.IGNORECASE,
)


def _matches(sentence: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", sentence)  # fullwidth letters and the like
    hits = []
    for name, rule in RULES.items():
        if rule.search(folded) and (
            name not in NEEDS_MODEL_CONTEXT or _MODEL_CONTEXT.search(folded)
        ):
            hits.append(name)
    return hits


def neutralise(text: str) -> tuple[str, Counter[str]]:
    """The text without the sentences that match a rule, and how many each rule removed."""
    found: Counter[str] = Counter()
    out: list[str] = []
    for line in text.split("\n"):
        parts = _SPLIT.split(line)
        sentences, separators = parts[0::2], parts[1::2]
        kept: list[str] = []
        for index, sentence in enumerate(sentences):
            hits = _matches(sentence)
            if hits:
                found.update(hits)
                continue
            kept.append(sentence + (separators[index] if index < len(separators) else ""))
        rebuilt = "".join(kept).rstrip()
        if rebuilt.strip() or not line.strip():
            out.append(rebuilt if kept else line)
    return "\n".join(out), found
