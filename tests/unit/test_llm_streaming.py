from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from eka.llm.base import LLMError, LLMRequest, RateLimitedError, ReplayMissError, word_pieces
from eka.llm.budget import BudgetedClient, RequestBudget
from eka.llm.providers import FakeClient, GeminiClient, GroqClient
from eka.llm.record_replay import RecordReplayClient


def req(text: str = "hi") -> LLMRequest:
    return LLMRequest.model_validate(
        {
            "model": "m1",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": text}],
        }
    )


def sse(*events: Any) -> list[bytes]:
    out: list[bytes] = []
    for e in events:
        out.append((e if isinstance(e, str) else f"data: {json.dumps(e)}").encode() + b"\n")
        out.append(b"\n")
    return out


def gemini_event(text: str) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def transport(status: int, lines: list[bytes], seen: list[Any] | None = None) -> Any:
    def call(url: str, headers: dict[str, str], body: bytes, timeout: float) -> Any:
        if seen is not None:
            seen.append((url, headers, json.loads(body)))
        return status, {"Retry-After": "9"} if status == 429 else {}, iter(lines)

    return call


# ---- word pieces ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["", "one", "two words", " leading", "trailing ", "a  b", "x y z "]
)
def test_pieces_always_join_back_to_the_text(text: str) -> None:
    assert "".join(word_pieces(text)) == text


# ---- Gemini ---------------------------------------------------------------------------------


def test_gemini_streams_text_and_skips_events_without_any() -> None:
    seen: list[Any] = []
    lines = sse(
        gemini_event("Hello "),
        {"usageMetadata": {"promptTokenCount": 3}},
        gemini_event("world"),
        "data: [DONE]",
    )
    client = GeminiClient(SecretStr("k"), stream_transport=transport(200, lines, seen))
    assert list(client.stream(req())) == ["Hello ", "world"]
    url, headers, payload = seen[0]
    assert url.endswith(":streamGenerateContent?alt=sse") and "m1" in url
    assert headers["x-goog-api-key"] == "k" and "generationConfig" in payload


def test_gemini_rate_limit_is_raised_by_the_call_not_by_iterating() -> None:
    sleeps: list[float] = []
    client = GeminiClient(
        SecretStr("k"), stream_transport=transport(429, [b"slow down"]), sleep=sleeps.append
    )
    with pytest.raises(RateLimitedError) as info:
        client.stream(req())  # no iteration needed
    assert info.value.retry_after == 9.0 and sleeps == [9.0, 9.0]


def test_gemini_other_errors_and_bad_events_surface_clearly() -> None:
    bad = GeminiClient(SecretStr("secret-key"), stream_transport=transport(400, [b"bad request"]))
    with pytest.raises(LLMError, match="HTTP 400") as info:
        bad.stream(req())
    assert "secret-key" not in str(info.value)
    garbled = GeminiClient(
        SecretStr("k"), stream_transport=transport(200, sse(gemini_event("ok "), "data: {oops"))
    )
    pieces = garbled.stream(req())
    assert next(pieces) == "ok "
    with pytest.raises(LLMError, match="unreadable"):
        next(pieces)


# ---- Groq -----------------------------------------------------------------------------------


def delta(content: str | None, role: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {}
    if role:
        d["role"] = role
    if content is not None:
        d["content"] = content
    return {"choices": [{"delta": d}]}


def test_groq_streams_deltas_and_stops_at_done() -> None:
    seen: list[Any] = []
    lines = sse(
        delta(None, role="assistant"), delta("Hi "), delta(""), delta("there"), "data: [DONE]",
        delta("never read"),
    )  # fmt: skip
    client = GroqClient(SecretStr("k"), stream_transport=transport(200, lines, seen))
    assert list(client.stream(req())) == ["Hi ", "there"]
    url, headers, payload = seen[0]
    assert url.endswith("/chat/completions") and payload["stream"] is True
    assert headers["Authorization"] == "Bearer k"


def test_groq_rate_limit_fails_before_any_piece() -> None:
    client = GroqClient(
        SecretStr("k"), stream_transport=transport(429, [b""]), sleep=lambda s: None
    )
    with pytest.raises(RateLimitedError):
        client.stream(req())


# ---- recording ------------------------------------------------------------------------------


def test_a_streamed_call_is_recorded_and_replays_as_words_and_as_a_whole(tmp_path: Path) -> None:
    cassette = tmp_path / "c.jsonl"
    fake = FakeClient(lambda r: "The answer is 29 days [1].")
    rec = RecordReplayClient(fake, cassette, "record")
    assert "".join(rec.stream(req())) == "The answer is 29 days [1]."
    assert fake.streams == 1 and rec.live_calls == 1

    replay = RecordReplayClient(None, cassette, "replay")
    pieces = list(replay.stream(req()))
    assert "".join(pieces) == "The answer is 29 days [1]." and len(pieces) == 6
    assert replay.complete(req()).text == "The answer is 29 days [1]."  # the same recording
    assert replay.live_calls == 0


def test_a_recorded_stream_is_served_from_the_cassette_without_a_second_live_call(
    tmp_path: Path,
) -> None:
    fake = FakeClient(lambda r: "once")
    rec = RecordReplayClient(fake, tmp_path / "c.jsonl", "record")
    list(rec.stream(req()))
    list(rec.stream(req()))
    assert fake.streams == 1 and rec.hits == 1


def test_a_stream_that_is_abandoned_midway_is_not_recorded(tmp_path: Path) -> None:
    cassette = tmp_path / "c.jsonl"
    rec = RecordReplayClient(FakeClient(lambda r: "a b c d e"), cassette, "record")
    pieces = rec.stream(req())
    next(pieces)
    pieces.close()  # type: ignore[attr-defined]
    assert not cassette.exists() or cassette.read_text(encoding="utf-8") == ""
    with pytest.raises(ReplayMissError):
        RecordReplayClient(None, cassette, "replay").stream(req())


def test_replay_misses_are_raised_by_the_call_with_the_usual_message(tmp_path: Path) -> None:
    replay = RecordReplayClient(None, tmp_path / "none.jsonl", "replay")
    with pytest.raises(ReplayMissError, match="re-record required"):
        replay.stream(req("never recorded"))


def test_live_streams_are_not_recorded_and_errors_before_the_first_piece_surface(
    tmp_path: Path,
) -> None:
    cassette = tmp_path / "c.jsonl"
    live = RecordReplayClient(FakeClient(lambda r: "x y"), cassette, "live")
    assert "".join(live.stream(req())) == "x y" and not cassette.exists()

    class Refusing:
        provider = "fake"

        def stream(self, request: LLMRequest) -> Iterator[str]:
            raise RateLimitedError("busy", 3.0)

        def complete(self, request: LLMRequest) -> Any:
            raise AssertionError("not used")

    with pytest.raises(RateLimitedError):
        RecordReplayClient(Refusing(), cassette, "record").stream(req())


def test_a_client_that_cannot_stream_says_so(tmp_path: Path) -> None:
    class Plain:
        provider = "plain"

        def complete(self, request: LLMRequest) -> Any:
            raise AssertionError("not used")

    with pytest.raises(LLMError, match="cannot stream"):
        RecordReplayClient(Plain(), tmp_path / "c.jsonl", "record").stream(req())


# ---- budget ---------------------------------------------------------------------------------


def test_a_stream_counts_once_against_the_daily_budget(tmp_path: Path) -> None:
    budget = RequestBudget(tmp_path / "b.json", {"fake": 2})
    client = BudgetedClient(FakeClient(lambda r: "a b"), budget)
    list(client.stream(req("1")))
    list(client.stream(req("2")))
    assert budget.used("fake") == 2
    from eka.llm.base import BudgetExceededError

    with pytest.raises(BudgetExceededError):
        client.stream(req("3"))
