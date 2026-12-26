"""Build the model clients the evaluation and the API share."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr

from eka.config import Settings
from eka.llm.base import LLMClient
from eka.llm.budget import BudgetedClient, PacedClient, RequestBudget
from eka.llm.config import ModelRole
from eka.llm.providers import GeminiClient, GroqClient
from eka.llm.record_replay import Mode, RecordReplayClient


class MissingKeyError(Exception):
    """A live call was requested but its API key is not set."""


def live_client(role: ModelRole, settings: Settings) -> LLMClient:
    key: SecretStr | None
    if role.provider == "gemini":
        key = settings.gemini_api_key
    elif role.provider == "groq":
        key = settings.groq_api_key
    else:
        raise MissingKeyError(f"no live client for provider {role.provider!r}")
    if key is None or not key.get_secret_value().strip():
        env = f"EKA_{role.provider.upper()}_API_KEY"
        raise MissingKeyError(f"{env} is not set; add it to .env (never commit it)")
    return GeminiClient(key) if role.provider == "gemini" else GroqClient(key)


def build_client(
    role: ModelRole,
    settings: Settings,
    mode: Mode,
    cassette: Path,
    budget: RequestBudget | None,
    per_minute: int | None = None,
) -> RecordReplayClient:
    """Replay never needs a key. Record and live wrap the real client in the daily budget."""
    if mode == "replay":
        return RecordReplayClient(None, cassette, "replay")
    inner: LLMClient = live_client(role, settings)
    if per_minute:
        inner = PacedClient(inner, per_minute)
    if budget is not None:
        inner = BudgetedClient(inner, budget)
    return RecordReplayClient(inner, cassette, mode)
