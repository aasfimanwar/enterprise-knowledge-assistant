"""Gemini and Groq over plain HTTPS, plus a deterministic fake for tests.

The HTTP layer is injectable so tests never touch the network. A 429 is retried a few times,
honouring Retry-After, then surfaces as ``RateLimitedError`` instead of crashing a long run.
API keys are sent in headers only; they are never part of a request key or a recording.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

from pydantic import SecretStr

from eka.llm.base import LLMError, LLMRequest, LLMResponse, RateLimitedError, word_pieces

#: (url, headers, body, timeout) -> (status, response headers, response body)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]
#: Same, but the body arrives as lines, so the caller can use text before the reply has finished.
StreamTransport = Callable[
    [str, dict[str, str], bytes, float], tuple[int, dict[str, str], Iterator[bytes]]
]
MAX_ATTEMPTS = 3
#: Sent on every call. urllib's default agent is refused by Cloudflare (403, "error code: 1010"),
#: which fronts Groq's API.
USER_AGENT = "enterprise-knowledge-assistant/0.1"


def _request(url: str, headers: dict[str, str], body: bytes) -> urllib.request.Request:
    return urllib.request.Request(  # noqa: S310  callers check for https first
        url, data=body, headers={"User-Agent": USER_AGENT, **headers}, method="POST"
    )


def urllib_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    if not url.startswith("https://"):
        raise LLMError("only https endpoints are allowed")
    req = _request(url, headers, body)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise LLMError(f"network error: {exc}") from exc


def urllib_stream_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, dict[str, str], Iterator[bytes]]:
    if not url.startswith("https://"):
        raise LLMError("only https endpoints are allowed")
    req = _request(url, headers, body)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), iter([exc.read()])
    except (urllib.error.URLError, TimeoutError) as exc:
        raise LLMError(f"network error: {exc}") from exc

    def lines() -> Iterator[bytes]:
        try:
            yield from resp
        except (OSError, TimeoutError) as exc:
            raise LLMError(f"stream interrupted: {exc}") from exc
        finally:
            resp.close()

    return resp.status, dict(resp.headers.items()), lines()


_RETRY_DELAY_BODY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
_TRY_AGAIN = re.compile(
    r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)s)?", re.IGNORECASE
)
_DAILY = re.compile(r"per\s?day|perday|daily", re.IGNORECASE)
MAX_WAIT_S = 90.0


def _pretty(seconds: float) -> str:
    minutes = round(seconds / 60)
    if seconds < 90:
        return f"{round(seconds)} seconds"
    return f"about {minutes} minutes" if minutes < 120 else f"about {round(minutes / 60)} hours"


def _excerpt(data: bytes, limit: int = 300) -> str:
    """The start of an error body, on one line. Provider error bodies name the quota that was hit;
    they never contain our key (it travels only in a request header)."""
    return " ".join(data.decode("utf-8", "replace").split())[:limit]


def _throttle_wait(headers: dict[str, str], body: bytes) -> float | None:
    """How long the provider says to wait: its Retry-After header, else the retryDelay in the body
    (Gemini puts it there)."""
    header = _retry_after(headers)
    if header is not None:
        return header
    text = body.decode("utf-8", "replace")
    match = _RETRY_DELAY_BODY.search(text)
    if match:
        return float(match.group(1))
    spoken = _TRY_AGAIN.search(text)  # Groq writes it in words: "Please try again in 14m24s."
    if spoken and any(spoken.groups()):
        hours, minutes, seconds = (float(g) if g else 0.0 for g in spoken.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


def _retry_after(headers: dict[str, str]) -> float | None:
    lowered = {k.lower(): v for k, v in headers.items()}
    try:
        return float(lowered.get("retry-after", ""))
    except ValueError:
        return None


def _post_stream(
    transport: StreamTransport,
    sleep: Callable[[float], None],
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> Iterator[bytes]:
    """Open a streaming call. Rate limits and server errors are handled here, before the first
    byte reaches the caller, so a failure can still be reported as an ordinary error response."""
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        status, resp_headers, lines = transport(url, headers, body, timeout)
        if status == 429:
            wait = _retry_after(resp_headers)
            if attempt < MAX_ATTEMPTS:
                sleep(min(wait if wait is not None else 2.0**attempt, 60.0))
                continue
            raise RateLimitedError("provider returned 429 after retries", wait)
        if status >= 500 and attempt < MAX_ATTEMPTS:
            sleep(2.0**attempt)
            continue
        if status != 200:
            detail = b"".join(lines)[:200].decode("utf-8", "replace")
            raise LLMError(f"HTTP {status}: {detail}")
        return lines
    raise LLMError("unreachable")  # pragma: no cover


def _sse_events(lines: Iterator[bytes]) -> Iterator[dict[str, Any]]:
    """The JSON objects in a server-sent-events stream. ``data: [DONE]`` ends it."""
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except json.JSONDecodeError as exc:
            raise LLMError("the provider sent an unreadable stream event") from exc
        if isinstance(event, dict):
            yield event


def _post_json(
    transport: Transport,
    sleep: Callable[[float], None],
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    retry_after: float | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        status, resp_headers, data = transport(url, headers, body, timeout)
        if status == 429:
            retry_after = _throttle_wait(resp_headers, data)
            detail = _excerpt(data)
            if _DAILY.search(detail):
                # Retrying a spent daily quota only burns time; say so and stop.
                when = (
                    f" (the provider says to try again in {_pretty(retry_after)})"
                    if retry_after
                    else ""
                )
                raise RateLimitedError(
                    f"daily quota is used up{when}: {detail}", retry_after, daily=True
                )
            if attempt < MAX_ATTEMPTS:
                wait = retry_after if retry_after is not None else 2.0**attempt
                sleep(min(wait, MAX_WAIT_S))
                continue
            raise RateLimitedError(f"provider returned 429 after retries: {detail}", retry_after)
        if status >= 500 and attempt < MAX_ATTEMPTS:
            sleep(2.0**attempt)
            continue
        if status != 200:
            raise LLMError(f"HTTP {status}: {data[:200].decode('utf-8', 'replace')}")
        parsed: dict[str, Any] = json.loads(data)
        return parsed
    raise LLMError("unreachable")  # pragma: no cover


class GeminiClient:
    provider = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    STREAM_URL = (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
        "?alt=sse"
    )

    def __init__(
        self,
        api_key: SecretStr,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
        stream_transport: StreamTransport = urllib_stream_transport,
    ) -> None:
        self._key = api_key
        self._transport = transport
        self._stream_transport = stream_transport
        self._sleep = sleep
        self._timeout = timeout

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in request.messages
            if m.role != "system"
        ]
        config: dict[str, Any] = {
            "temperature": request.temperature,
            "maxOutputTokens": request.max_tokens,
        }
        if request.json_mode:
            config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": contents, "generationConfig": config}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    def stream(self, request: LLMRequest) -> Iterator[str]:
        lines = _post_stream(
            self._stream_transport,
            self._sleep,
            self.STREAM_URL.format(model=request.model),
            {"Content-Type": "application/json", "x-goog-api-key": self._key.get_secret_value()},
            self._payload(request),
            self._timeout,
        )
        return self._pieces(lines)

    @staticmethod
    def _pieces(lines: Iterator[bytes]) -> Iterator[str]:
        for event in _sse_events(lines):
            try:
                parts = event["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError, TypeError):
                continue  # for example a final usage-only event
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            if text:
                yield text

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._payload(request)
        data = _post_json(
            self._transport,
            self._sleep,
            self.URL.format(model=request.model),
            {"Content-Type": "application/json", "x-goog-api-key": self._key.get_secret_value()},
            payload,
            self._timeout,
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected Gemini response shape: {str(data)[:200]}") from exc
        usage = data.get("usageMetadata", {})
        return LLMResponse(
            text=text,
            model=request.model,
            provider=self.provider,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


class GroqClient:
    provider = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: SecretStr,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
        stream_transport: StreamTransport = urllib_stream_transport,
    ) -> None:
        self._key = api_key
        self._transport = transport
        self._stream_transport = stream_transport
        self._sleep = sleep
        self._timeout = timeout

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._key.get_secret_value()}",
        }

    def stream(self, request: LLMRequest) -> Iterator[str]:
        lines = _post_stream(
            self._stream_transport,
            self._sleep,
            self.URL,
            self._headers(),
            {**self._payload(request), "stream": True},
            self._timeout,
        )
        return self._pieces(lines)

    @staticmethod
    def _pieces(lines: Iterator[bytes]) -> Iterator[str]:
        for event in _sse_events(lines):
            try:
                text = event["choices"][0]["delta"].get("content")
            except (KeyError, IndexError, TypeError, AttributeError):
                continue
            if isinstance(text, str) and text:
                yield text

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload = self._payload(request)
        data = _post_json(
            self._transport,
            self._sleep,
            self.URL,
            self._headers(),
            payload,
            self._timeout,
        )
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected Groq response shape: {str(data)[:200]}") from exc
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            model=request.model,
            provider=self.provider,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


class FakeClient:
    """Deterministic stand-in for tests: ``handler`` maps a request to the reply text."""

    provider = "fake"

    def __init__(self, handler: Callable[[LLMRequest], str]) -> None:
        self._handler = handler
        self.calls = 0
        self.streams = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self._handler(request), model=request.model, provider=self.provider)

    def stream(self, request: LLMRequest) -> Iterator[str]:
        """The reply a word at a time; the pieces join back to the text."""
        self.streams += 1
        return iter(word_pieces(self._handler(request)))
