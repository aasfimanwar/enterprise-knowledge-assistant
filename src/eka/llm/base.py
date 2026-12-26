"""One request/response shape for every provider, and the key that identifies a request."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict


class LLMError(Exception):
    """A provider call failed."""


class RateLimitedError(LLMError):
    """The provider answered 429 (or the quota is exhausted)."""

    def __init__(self, message: str, retry_after: float | None = None, daily: bool = False) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        #: True when the provider said the per-day quota is spent: waiting a minute will not help.
        self.daily = daily


class BudgetExceededError(LLMError):
    """The local requests-per-day budget would be exceeded; no call was made."""


class ReplayMissError(LLMError):
    """Replay mode found no recording for this exact request."""


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    """Everything that can change the answer. The recording key is a hash of all of it."""

    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.0
    max_tokens: int = 512
    json_mode: bool = False

    def key(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient(Protocol):
    @property
    def provider(self) -> str: ...

    def complete(self, request: LLMRequest) -> LLMResponse: ...


class StreamingClient(LLMClient, Protocol):
    def stream(self, request: LLMRequest) -> Iterator[str]:
        """The reply as it is produced. Errors that happen before the first piece (a rate limit,
        a bad request) are raised by this call, not later by the iterator."""
        ...


def word_pieces(text: str) -> list[str]:
    """Split text into pieces that join back to exactly the text (used to replay a recording)."""
    parts = text.split(" ")
    pieces = [p + " " for p in parts[:-1]]
    if parts[-1]:
        pieces.append(parts[-1])
    return pieces
