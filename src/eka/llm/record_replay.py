"""VCR-style recording so CI never makes a live call (ADR-005, ADR-006).

``replay`` (the default) answers only from the cassette and fails with "re-record required" when
the request hash is unknown. ``record`` answers from the cassette when it can and otherwise makes
one live call and stores it. ``live`` never reads or writes the cassette.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from eka.llm.base import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    ReplayMissError,
    word_pieces,
)

Mode = Literal["replay", "record", "live"]


class RecordReplayClient:
    def __init__(self, inner: LLMClient | None, cassette: Path, mode: Mode = "replay") -> None:
        if mode != "replay" and inner is None:
            raise ValueError(f"mode {mode!r} needs a live client")
        self._inner = inner
        self._path = cassette
        self.mode = mode
        self._entries: dict[str, LLMResponse] = {}
        self.hits = 0
        self.live_calls = 0
        if mode != "live" and cassette.exists():
            for line in cassette.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._entries[row["key"]] = LLMResponse.model_validate(row["response"])

    @property
    def provider(self) -> str:
        return self._inner.provider if self._inner else "replay"

    def _miss(self, key: str, request: LLMRequest) -> ReplayMissError:
        return ReplayMissError(
            f"re-record required: no recording for request {key[:12]} "
            f"(model {request.model}) in {self._path}. CI never makes a live call; "
            "record locally with --mode record and commit the cassette."
        )

    def _store(self, key: str, request: LLMRequest, response: LLMResponse) -> None:
        self._entries[key] = response
        self._path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "key": key,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "request": request.model_dump(mode="json"),
            "response": response.model_dump(mode="json"),
        }
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    def stream(self, request: LLMRequest) -> Iterator[str]:
        """Same recordings as ``complete``: a streamed call stores its full text, and replay
        re-emits any recording word by word. Only a stream that ran to the end is recorded."""
        key = request.key()
        if self.mode != "live" and key in self._entries:
            self.hits += 1
            return iter(word_pieces(self._entries[key].text))
        if self.mode == "replay":
            raise self._miss(key, request)
        stream = getattr(self._inner, "stream", None)
        if stream is None:
            raise LLMError("this model client cannot stream")
        live: Iterator[str] = stream(request)  # raises here on a rate limit or bad request
        return self._record_stream(live, request, key)

    def _record_stream(self, live: Iterator[str], request: LLMRequest, key: str) -> Iterator[str]:
        pieces: list[str] = []
        for piece in live:
            pieces.append(piece)
            yield piece
        self.live_calls += 1
        if self.mode == "record":
            provider = self._inner.provider if self._inner else "unknown"
            self._store(
                key,
                request,
                LLMResponse(text="".join(pieces), model=request.model, provider=provider),
            )

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request.key()
        if self.mode != "live" and key in self._entries:
            self.hits += 1
            return self._entries[key]
        if self.mode == "replay":
            raise self._miss(key, request)
        assert self._inner is not None  # noqa: S101  checked in __init__
        response = self._inner.complete(request)
        self.live_calls += 1
        if self.mode == "record":
            self._store(key, request, response)
        return response
