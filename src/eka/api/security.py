"""Request-level protections: body size, per-user rate limit, bearer-token parsing."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

MAX_BODY_BYTES = 8 * 1024
MAX_BUCKETS = 10_000

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


class BodyLimitMiddleware:
    """Reject request bodies over the limit, by declared length or by bytes actually received
    (a client can lie about Content-Length, or use chunked transfer)."""

    def __init__(
        self, app: Callable[[Scope, Receive, Send], Awaitable[None]], max_bytes: int
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            await self._reject(send)
            return
        received = 0
        rejected = False

        async def limited() -> Message:
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    rejected = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def guarded_send(message: Message) -> None:
            if rejected:
                return
            await send(message)

        await self.app(scope, limited, guarded_send)
        if rejected:
            await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        body = b'{"error":"request_too_large"}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class RateLimiter:
    """A token bucket per subject, in memory (Redis-backed in Phase 5). ``allow`` returns
    (allowed, seconds to wait)."""

    def __init__(
        self,
        rate_per_min: float,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rate_per_s = rate_per_min / 60.0
        self.burst = float(burst)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, subject: str) -> tuple[bool, float]:
        now = self._clock()
        tokens, last = self._buckets.get(subject, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate_per_s)
        if tokens >= 1.0:
            self._store(subject, tokens - 1.0, now)
            return True, 0.0
        self._store(subject, tokens, now)
        return False, (1.0 - tokens) / self.rate_per_s if self.rate_per_s > 0 else 60.0

    def _store(self, subject: str, tokens: float, now: float) -> None:
        if subject not in self._buckets and len(self._buckets) >= MAX_BUCKETS:
            # Drop the least recently used half rather than grow without bound.
            oldest = sorted(self._buckets, key=lambda k: self._buckets[k][1])[: MAX_BUCKETS // 2]
            for key in oldest:
                del self._buckets[key]
        self._buckets[subject] = (tokens, now)


def bearer_token(header: str | None) -> str | None:
    """The token from ``Authorization: Bearer <token>``, or None if absent or malformed."""
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token or " " in token:
        return None
    return token
