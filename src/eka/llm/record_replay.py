"""VCR-style recording so CI never makes a live call (ADR-005, ADR-006).

``replay`` (the default) answers only from the cassette and fails with "re-record required" when
the request hash is unknown. ``record`` answers from the cassette when it can and otherwise makes
one live call and stores it. ``live`` never reads or writes the cassette.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from eka.llm.base import LLMClient, LLMRequest, LLMResponse, ReplayMissError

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

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request.key()
        if self.mode != "live" and key in self._entries:
            self.hits += 1
            return self._entries[key]
        if self.mode == "replay":
            raise ReplayMissError(
                f"re-record required: no recording for request {key[:12]} "
                f"(model {request.model}) in {self._path}. CI never makes a live call; "
                "record locally with --mode record and commit the cassette."
            )
        assert self._inner is not None  # noqa: S101  checked in __init__
        response = self._inner.complete(request)
        self.live_calls += 1
        if self.mode == "record":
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
        return response
