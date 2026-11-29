"""Gemini and Groq over plain HTTPS, plus a deterministic fake for tests.

The HTTP layer is injectable so tests never touch the network. A 429 is retried a few times,
honouring Retry-After, then surfaces as ``RateLimitedError`` instead of crashing a long run.
API keys are sent in headers only; they are never part of a request key or a recording.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from pydantic import SecretStr

from eka.llm.base import LLMError, LLMRequest, LLMResponse, RateLimitedError

#: (url, headers, body, timeout) -> (status, response headers, response body)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]
MAX_ATTEMPTS = 3


def urllib_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    if not url.startswith("https://"):
        raise LLMError("only https endpoints are allowed")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise LLMError(f"network error: {exc}") from exc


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
            lowered = {k.lower(): v for k, v in resp_headers.items()}
            try:
                retry_after = float(lowered.get("retry-after", ""))
            except ValueError:
                retry_after = None
            if attempt < MAX_ATTEMPTS:
                sleep(min(retry_after if retry_after is not None else 2.0**attempt, 60.0))
                continue
            raise RateLimitedError("provider returned 429 after retries", retry_after)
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

    def __init__(
        self,
        api_key: SecretStr,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
    ) -> None:
        self._key = api_key
        self._transport = transport
        self._sleep = sleep
        self._timeout = timeout

    def complete(self, request: LLMRequest) -> LLMResponse:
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
    ) -> None:
        self._key = api_key
        self._transport = transport
        self._sleep = sleep
        self._timeout = timeout

    def complete(self, request: LLMRequest) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_json(
            self._transport,
            self._sleep,
            self.URL,
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key.get_secret_value()}",
            },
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

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self._handler(request), model=request.model, provider=self.provider)
