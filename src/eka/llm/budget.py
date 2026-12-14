"""A local requests-per-day counter. Limits come from config because published free-tier limits
differ by source and by project (ADR-005). The day is the UTC date; keep the limit below the
provider's real one to leave room for the reset-time difference."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path

from eka.llm.base import BudgetExceededError, LLMClient, LLMError, LLMRequest, LLMResponse


def _today() -> date:
    return datetime.now(UTC).date()


class RequestBudget:
    def __init__(
        self, path: Path, limits: dict[str, int], today: Callable[[], date] = _today
    ) -> None:
        self._path = path
        self._limits = limits
        self._today = today

    def _load(self) -> dict[str, int]:
        if not self._path.exists():
            return {}
        data = json.loads(self._path.read_text(encoding="utf-8"))
        if data.get("date") != self._today().isoformat():
            return {}
        counts: dict[str, int] = data.get("counts", {})
        return counts

    def used(self, provider: str) -> int:
        return self._load().get(provider, 0)

    def remaining(self, provider: str) -> int | None:
        limit = self._limits.get(provider)
        return None if limit is None else max(limit - self.used(provider), 0)

    def reserve(self, provider: str) -> None:
        limit = self._limits.get(provider)
        counts = self._load()
        if limit is not None and counts.get(provider, 0) >= limit:
            raise BudgetExceededError(
                f"{provider}: {counts.get(provider, 0)} of {limit} requests used today "
                "(limit from config/llm.yaml). Re-run tomorrow; recorded calls resume for free."
            )
        counts[provider] = counts.get(provider, 0) + 1
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({"date": self._today().isoformat(), "counts": counts}), encoding="utf-8"
        )


class BudgetedClient:
    """Counts every live call against the daily budget before making it."""

    def __init__(self, inner: LLMClient, budget: RequestBudget) -> None:
        self._inner = inner
        self._budget = budget

    @property
    def provider(self) -> str:
        return self._inner.provider

    def complete(self, request: LLMRequest) -> LLMResponse:
        self._budget.reserve(self._inner.provider)
        return self._inner.complete(request)

    def stream(self, request: LLMRequest) -> Iterator[str]:
        stream = getattr(self._inner, "stream", None)
        if stream is None:
            raise LLMError(f"{self._inner.provider} cannot stream")
        self._budget.reserve(self._inner.provider)
        pieces: Iterator[str] = stream(request)
        return pieces
