"""The grounded answerer: refuse before spending a model call when the evidence is weak, otherwise
answer only from the retrieved passages, with numbered citations (ADR-024)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from eka.llm.base import ChatMessage, LLMClient, LLMError, LLMRequest, LLMResponse
from eka.llm.config import ModelRole
from eka.retrieval.baseline import RetrievedChunk
from eka.security.invisible import strip_invisible
from eka.security.output import AnswerCleaner

PROMPT_NAME = "grounded-v1"
PROMPT_PATH = Path(__file__).parent / "prompts" / f"{PROMPT_NAME}.md"
REFUSAL_SENTINEL = "NOT_ENOUGH_EVIDENCE"
MAX_PASSAGES = 5
MAX_CONTEXT_WORDS = 1500

# One marker may name several passages: "[1]" or "[1, 2, 5]".
_CITATION = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_MD_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_URL = re.compile(r"https?://[^\s<>)\]]+")


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    sha: str


def load_prompt(path: Path = PROMPT_PATH) -> Prompt:
    text = path.read_text(encoding="utf-8").strip()
    return Prompt(path.stem, text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12])


def _attr(value: str) -> str:
    return (
        strip_invisible(value)
        .replace('"', "'")
        .replace("\n", " ")
        .replace("<", "(")
        .replace(">", ")")
    )


def _body(text: str) -> str:
    # A document must not be able to close its own passage tag and write outside it.
    text = strip_invisible(text)  # no hidden text: what the model reads is what a person can see
    return re.sub(r"</?\s*passage", "(passage", text, flags=re.IGNORECASE)


def select_passages(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    chosen: list[RetrievedChunk] = []
    words = 0
    for chunk in chunks[:MAX_PASSAGES]:
        count = len(chunk.text.split())
        if chosen and words + count > MAX_CONTEXT_WORDS:
            break
        chosen.append(chunk)
        words += count
    return chosen


def format_passages(passages: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for n, c in enumerate(passages, start=1):
        status = "current" if c.is_current else "superseded"
        version = f' version="{_attr(c.version)}"' if c.version else ""
        blocks.append(
            f'<passage n="{n}" title="{_attr(c.title)}" source="{_attr(c.uri)}"{version} '
            f'status="{status}">\n{_body(c.text)}\n</passage>'
        )
    return "\n\n".join(blocks)


def scrub_links(answer: str, source_text: str) -> tuple[str, int]:
    """Remove links the sources do not contain. Markdown links keep their visible text."""
    removed = 0

    def keep_text(match: re.Match[str]) -> str:
        nonlocal removed
        if match.group(2) in source_text:
            return match.group(0)
        removed += 1
        return match.group(1)

    answer = _MD_LINK.sub(keep_text, answer)

    def drop(match: re.Match[str]) -> str:
        nonlocal removed
        if match.group(0).rstrip(".,;:") in source_text:
            return match.group(0)
        removed += 1
        return ""

    return _URL.sub(drop, answer).strip(), removed


def read_citations(text: str, passages: int) -> tuple[list[int], str]:
    """Every passage number the text cites, and the text with markers to missing passages removed
    (a marker that points at nothing is worse than no marker)."""
    numbers: list[int] = []

    def keep(match: re.Match[str]) -> str:
        found = [int(n) for n in match.group(1).split(",")]
        numbers.extend(found)
        valid = [n for n in found if 1 <= n <= passages]
        if len(valid) == len(found):
            return match.group(0)
        return f"[{', '.join(map(str, valid))}]" if valid else ""

    cleaned = _CITATION.sub(keep, text)
    if cleaned != text:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return numbers, cleaned


@dataclass
class GroundedAnswer:
    text: str
    refused: bool
    refusal_reason: str | None
    cited_indexes: list[int]
    invalid_citations: list[int]
    cited_uris: list[str]
    passages: list[RetrievedChunk]
    prompt: str
    prompt_sha: str
    model: str
    request_key: str | None
    response: LLMResponse | None
    links_removed: int = 0
    context_uris: list[str] = field(default_factory=list)


class GroundedAnswerer:
    def __init__(
        self,
        client: LLMClient,
        role: ModelRole,
        prompt: Prompt | None = None,
        threshold: float | None = None,
        cleaner: AnswerCleaner | None = None,
    ) -> None:
        self.cleaner = cleaner
        self.client = client
        self.role = role
        self.prompt = prompt or load_prompt()
        self.threshold = threshold

    def build_request(self, question: str, passages: Sequence[RetrievedChunk]) -> LLMRequest:
        user = f"{format_passages(passages)}\n\nQuestion: {strip_invisible(question)}"
        return LLMRequest(
            model=self.role.model,
            messages=(
                ChatMessage(role="system", content=self.prompt.text),
                ChatMessage(role="user", content=user),
            ),
            temperature=self.role.temperature,
            max_tokens=self.role.max_tokens,
        )

    def _refused(self, reason: str, passages: list[RetrievedChunk]) -> GroundedAnswer:
        return GroundedAnswer(
            text="",
            refused=True,
            refusal_reason=reason,
            cited_indexes=[],
            invalid_citations=[],
            cited_uris=[],
            passages=passages,
            prompt=self.prompt.name,
            prompt_sha=self.prompt.sha,
            model=self.role.model,
            request_key=None,
            response=None,
            context_uris=[c.uri for c in passages],
        )

    def _pre_refusal(
        self, evidence_score: float | None, passages: list[RetrievedChunk]
    ) -> GroundedAnswer | None:
        if not passages:
            return self._refused("no_evidence", passages)
        if (
            self.threshold is not None
            and evidence_score is not None
            and evidence_score < self.threshold
        ):
            return self._refused("insufficient_evidence", passages)
        return None

    def _finish(
        self, request: LLMRequest, response: LLMResponse, passages: list[RetrievedChunk]
    ) -> GroundedAnswer:
        """Turn the model's raw reply into a checked answer (shared by streaming and not)."""
        raw = response.text.strip()
        if REFUSAL_SENTINEL in raw:
            answer = self._refused("model_declined", passages)
            answer.request_key, answer.response = request.key(), response
            return answer
        if self.cleaner is not None:
            raw, _report = self.cleaner.clean(raw)
        source_text = "\n".join(p.text for p in passages)
        text, removed = scrub_links(raw, source_text)
        numbers, text = read_citations(text, len(passages))
        valid = sorted({n for n in numbers if 1 <= n <= len(passages)})
        invalid = sorted({n for n in numbers if not 1 <= n <= len(passages)})
        return GroundedAnswer(
            text=text,
            refused=False,
            refusal_reason=None,
            cited_indexes=valid,
            invalid_citations=invalid,
            cited_uris=sorted({passages[n - 1].uri for n in valid}),
            passages=passages,
            prompt=self.prompt.name,
            prompt_sha=self.prompt.sha,
            model=self.role.model,
            request_key=request.key(),
            response=response,
            links_removed=removed,
            context_uris=[c.uri for c in passages],
        )

    def answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        evidence_score: float | None,
    ) -> GroundedAnswer:
        passages = select_passages(chunks)
        early = self._pre_refusal(evidence_score, passages)
        if early is not None:
            return early
        request = self.build_request(question, passages)
        return self._finish(request, self.client.complete(request), passages)

    def answer_stream(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        evidence_score: float | None,
    ) -> Iterator[tuple[str, str | GroundedAnswer]]:
        """Events: ``("token", text)`` as the model writes, then one ``("done", GroundedAnswer)``.

        Tokens are provisional. The final answer is checked as a whole (links removed, citation
        markers validated, refusals recognised), so a client must replace what it showed with the
        ``done`` answer. The start of the reply is held back until it is clear it is not the refusal
        sentinel, so a refusal never appears as text. Errors before the first piece (a rate limit)
        are raised by this call; nothing has been sent yet.
        """
        passages = select_passages(chunks)
        early = self._pre_refusal(evidence_score, passages)
        if early is not None:
            return iter([("done", early)])
        stream = getattr(self.client, "stream", None)
        if stream is None:
            raise LLMError("this model client cannot stream")
        request = self.build_request(question, passages)
        live: Iterator[str] = stream(request)
        return self._events(live, request, passages)

    def _events(
        self, live: Iterator[str], request: LLMRequest, passages: list[RetrievedChunk]
    ) -> Iterator[tuple[str, str | GroundedAnswer]]:
        parts: list[str] = []
        held = ""
        deciding = True
        refusing = False
        for piece in live:
            parts.append(piece)
            if not deciding:
                if not refusing:
                    yield ("token", piece)
                continue
            held += piece
            probe = held.lstrip()
            if len(probe) < len(REFUSAL_SENTINEL) and REFUSAL_SENTINEL.startswith(probe):
                continue  # could still turn out to be the sentinel
            deciding = False
            refusing = probe.startswith(REFUSAL_SENTINEL)
            if not refusing:
                yield ("token", held)
            held = ""
        if deciding and held and not held.lstrip().startswith(REFUSAL_SENTINEL):
            yield ("token", held)  # a very short reply that never became the sentinel
        provider = getattr(self.client, "provider", "unknown")
        response = LLMResponse(text="".join(parts), model=self.role.model, provider=provider)
        yield ("done", self._finish(request, response, passages))
