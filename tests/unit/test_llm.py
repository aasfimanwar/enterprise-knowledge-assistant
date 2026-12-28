from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from pydantic import SecretStr

from eka.llm.base import (
    BudgetExceededError,
    ChatMessage,
    LLMError,
    LLMRequest,
    RateLimitedError,
    ReplayMissError,
)
from eka.llm.budget import BudgetedClient, RequestBudget
from eka.llm.config import LLMConfig, ModelRole, load_llm_config
from eka.llm.providers import (
    FakeClient,
    GeminiClient,
    GroqClient,
    urllib_stream_transport,
    urllib_transport,
)
from eka.llm.record_replay import RecordReplayClient


def req(text: str = "hi", model: str = "m1", **kw: object) -> LLMRequest:
    return LLMRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": text}],
            **kw,
        }
    )


def test_request_key_covers_every_field_that_changes_the_answer() -> None:
    base = req().key()
    assert req().key() == base
    assert req("other").key() != base
    assert req(model="m2").key() != base
    assert req(temperature=0.5).key() != base
    assert req(max_tokens=10).key() != base
    assert req(json_mode=True).key() != base


def test_record_then_replay_without_a_live_client(tmp_path: Path) -> None:
    cassette = tmp_path / "c.jsonl"
    fake = FakeClient(lambda r: f"echo:{r.messages[-1].content}")
    rec = RecordReplayClient(fake, cassette, "record")
    assert rec.complete(req("a")).text == "echo:a"
    assert rec.complete(req("a")).text == "echo:a"  # second call is served from the cassette
    assert fake.calls == 1 and rec.live_calls == 1 and rec.hits == 1
    replay = RecordReplayClient(None, cassette, "replay")
    assert replay.complete(req("a")).text == "echo:a"
    assert replay.live_calls == 0


def test_replay_miss_fails_with_re_record_required(tmp_path: Path) -> None:
    replay = RecordReplayClient(None, tmp_path / "none.jsonl", "replay")
    with pytest.raises(ReplayMissError, match="re-record required"):
        replay.complete(req("never recorded"))


def test_cassette_never_contains_credentials(tmp_path: Path) -> None:
    cassette = tmp_path / "c.jsonl"
    sentinel = "unit-test-sentinel-0001"  # gitleaks:allow  fake value, not a credential
    sent: list[dict[str, str]] = []

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        sent.append(headers)
        reply = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
        return 200, {}, json.dumps(reply).encode()

    client = RecordReplayClient(GroqClient(SecretStr(sentinel), transport), cassette, "record")
    client.complete(req())
    assert sentinel in json.dumps(sent)
    assert sentinel not in cassette.read_text(encoding="utf-8")


def test_live_mode_neither_reads_nor_writes_the_cassette(tmp_path: Path) -> None:
    cassette = tmp_path / "c.jsonl"
    client = RecordReplayClient(FakeClient(lambda r: "x"), cassette, "live")
    client.complete(req())
    assert not cassette.exists()


def test_modes_that_call_out_need_a_client(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a live client"):
        RecordReplayClient(None, tmp_path / "c.jsonl", "record")


def test_budget_blocks_before_the_call_and_resets_each_day(tmp_path: Path) -> None:
    day = {"d": date(2026, 11, 29)}
    budget = RequestBudget(tmp_path / "b.json", {"fake": 2}, today=lambda: day["d"])
    fake = FakeClient(lambda r: "x")
    client = BudgetedClient(fake, budget)
    client.complete(req("1"))
    client.complete(req("2"))
    with pytest.raises(BudgetExceededError, match="2 of 2"):
        client.complete(req("3"))
    assert fake.calls == 2 and budget.remaining("fake") == 0
    day["d"] = date(2026, 11, 30)
    client.complete(req("4"))
    assert budget.used("fake") == 1


def _scripted(statuses: list[int]) -> tuple[object, list[float]]:
    sleeps: list[float] = []
    queue = list(statuses)

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        status = queue.pop(0)
        if status == 200:
            reply = {
                "candidates": [{"content": {"parts": [{"text": "he"}, {"text": "llo"}]}}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
            }
            return 200, {}, json.dumps(reply).encode()
        return status, {"Retry-After": "7"}, b"no"

    return transport, sleeps


def test_gemini_parses_the_reply_and_retries_a_429() -> None:
    transport, _ = _scripted([429, 200])
    sleeps: list[float] = []
    client = GeminiClient(SecretStr("k"), transport, sleep=sleeps.append)  # type: ignore[arg-type]
    out = client.complete(req(json_mode=True))
    assert out.text == "hello" and out.input_tokens == 3 and out.output_tokens == 2
    assert sleeps == [7.0]


def test_gemini_gives_up_on_repeated_429_with_a_rate_limit_error() -> None:
    transport, _ = _scripted([429, 429, 429])
    client = GeminiClient(SecretStr("k"), transport, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(RateLimitedError) as info:
        client.complete(req())
    assert info.value.retry_after == 7.0


def test_other_http_errors_surface_without_the_key() -> None:
    transport, _ = _scripted([400])
    client = GeminiClient(SecretStr("topsecret"), transport, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="HTTP 400") as info:
        client.complete(req())
    assert "topsecret" not in str(info.value)


def test_gemini_maps_roles_and_system_instruction() -> None:
    seen: dict[str, object] = {}

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        seen["url"], seen["headers"], seen["body"] = url, headers, json.loads(body)
        return (
            200,
            {},
            json.dumps({"candidates": [{"content": {"parts": [{"text": "x"}]}}]}).encode(),
        )

    GeminiClient(SecretStr("k"), transport).complete(
        LLMRequest(
            model="gm",
            messages=(
                ChatMessage(role="system", content="rules"),
                ChatMessage(role="user", content="q"),
                ChatMessage(role="assistant", content="a"),
            ),
            json_mode=True,
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"] == {"parts": [{"text": "rules"}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert str(seen["url"]).endswith("/models/gm:generateContent")
    assert seen["headers"]["x-goog-api-key"] == "k"  # type: ignore[index]


def test_judge_family_must_differ_from_the_generator() -> None:
    role = {"provider": "p", "model": "m"}
    same = {
        "generator": {**role, "family": "google"},
        "judge": {**role, "family": "google"},
        "requests_per_day": {},
    }
    with pytest.raises(ValueError, match="different model family"):
        LLMConfig.model_validate(same).check_judge_separation()
    ok = LLMConfig(
        generator=ModelRole(provider="a", family="google", model="m"),
        judge=ModelRole(provider="b", family="meta", model="n"),
        requests_per_day={},
    )
    ok.check_judge_separation()


def test_committed_llm_config_loads_and_separates_the_judge() -> None:
    cfg = load_llm_config()
    assert cfg.generator.family != cfg.judge.family
    assert cfg.generator.temperature == 0.0 and cfg.judge.temperature == 0.0


@pytest.mark.parametrize("transport", [urllib_transport, urllib_stream_transport])
def test_live_transports_identify_themselves(
    transport: Callable[..., object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groq sits behind Cloudflare, which answers urllib's default agent with 403 "1010"."""
    sent: list[urllib.request.Request] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> object:
        sent.append(req)
        raise urllib.error.URLError("stop here")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(LLMError):
        transport("https://example.test", {"Content-Type": "application/json"}, b"{}", 1.0)
    agent = sent[0].get_header("User-agent")
    assert agent is not None
    assert agent.startswith("enterprise-knowledge-assistant/")


def _transport_with_bodies(
    replies: list[tuple[int, dict[str, str], bytes]],
) -> tuple[object, list[int]]:
    calls: list[int] = []
    queue = list(replies)

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append(1)
        return queue.pop(0)

    return transport, calls


_OK: tuple[int, dict[str, str], bytes] = (
    200,
    {},
    json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}).encode(),
)


def test_a_per_minute_limit_waits_the_delay_the_provider_names_in_its_body() -> None:
    body = b'{"error": {"details": [{"retryDelay": "47s"}]}}'
    transport, calls = _transport_with_bodies([(429, {}, body), _OK])
    sleeps: list[float] = []
    client = GeminiClient(SecretStr("k"), transport, sleep=sleeps.append)  # type: ignore[arg-type]
    assert client.complete(req()).text == "ok"
    assert sleeps == [47.0] and len(calls) == 2


def test_an_enormous_delay_is_capped_rather_than_slept_through() -> None:
    body = b'{"retryDelay": "3600s"}'
    transport, _ = _transport_with_bodies([(429, {}, body), _OK])
    sleeps: list[float] = []
    GeminiClient(SecretStr("k"), transport, sleep=sleeps.append).complete(req())  # type: ignore[arg-type]
    assert sleeps == [90.0]


def test_a_spent_daily_quota_stops_at_once_and_says_so() -> None:
    body = b'{"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel"}}'
    transport, calls = _transport_with_bodies([(429, {}, body)])
    client = GeminiClient(SecretStr("topsecret"), transport, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(RateLimitedError, match="daily quota") as info:
        client.complete(req())
    assert info.value.daily and len(calls) == 1  # no pointless retries
    assert "topsecret" not in str(info.value)


def test_a_429_that_never_clears_reports_what_the_provider_said() -> None:
    body = b'{"error": {"message": "Resource exhausted: per-minute tokens"}}'
    transport, _ = _transport_with_bodies([(429, {}, body)] * 3)
    client = GeminiClient(SecretStr("k"), transport, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(RateLimitedError, match="per-minute tokens") as info:
        client.complete(req())
    assert not info.value.daily


def test_paced_calls_are_spaced_and_the_first_is_not_delayed() -> None:
    from eka.llm.budget import PacedClient

    now = {"t": 100.0}
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now["t"] += seconds

    fake = FakeClient(lambda r: "x")
    paced = PacedClient(fake, per_minute=10, sleep=sleep, clock=lambda: now["t"])
    paced.complete(req("1"))
    paced.complete(req("2"))
    now["t"] += 2.0  # two seconds of other work between calls
    paced.complete(req("3"))
    assert sleeps == [6.0, 4.0] and fake.calls == 3


def test_the_committed_config_paces_both_providers() -> None:
    config = load_llm_config()
    assert config.requests_per_minute["gemini"] > 0 and config.requests_per_minute["groq"] > 0


def test_groqs_spoken_retry_time_is_understood_and_a_daily_limit_says_when() -> None:
    body = (
        b'{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` on requests per'
        b' day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s."}}'
    )
    transport, calls = _transport_with_bodies([(429, {}, body)])
    client = GroqClient(SecretStr("k"), transport, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(RateLimitedError, match="about 14 minutes") as info:
        client.complete(req())
    assert info.value.daily and info.value.retry_after == 14 * 60 + 24 and len(calls) == 1


def test_spoken_delays_in_hours_and_seconds() -> None:
    from eka.llm.providers import _throttle_wait

    assert _throttle_wait({}, b"Please try again in 1h2m3.5s.") == 3723.5
    assert _throttle_wait({}, b"Please try again in 850ms.") is None  # milliseconds: not parsed
    assert _throttle_wait({}, b"try again in 7s") == 7.0
