"""Fetching, parsing and caching an issuer's signing keys.

Only RSA (2048 bits or more) and EC P-256 public keys are loaded. Anything else in a key set,
including entries that carry private key material, is ignored rather than trusted.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

import jwt
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

MAX_DOCUMENT_BYTES = 256 * 1024
MIN_RSA_BITS = 2048


class AuthUnavailableError(Exception):
    """The issuer's keys cannot be obtained. Callers must fail closed (HTTP 503), not guess."""


def fetch_https_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    if not url.startswith("https://"):
        raise AuthUnavailableError("issuer documents must be fetched over https")
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read(MAX_DOCUMENT_BYTES + 1)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AuthUnavailableError(f"cannot reach issuer: {exc}") from exc
    if len(body) > MAX_DOCUMENT_BYTES:
        raise AuthUnavailableError("issuer document is too large")
    try:
        document = json.loads(body)
    except json.JSONDecodeError as exc:
        raise AuthUnavailableError("issuer document is not JSON") from exc
    if not isinstance(document, dict):
        raise AuthUnavailableError("issuer document is not an object")
    return document


def discover_jwks_uri(issuer: str, get: Callable[[str], dict[str, Any]] = fetch_https_json) -> str:
    """Read the discovery document and return the key-set URL. The document must name the very
    issuer we asked about (this blocks a mix-up where one issuer's metadata points at another's)."""
    document = get(issuer.rstrip("/") + "/.well-known/openid-configuration")
    if document.get("issuer") != issuer:
        raise AuthUnavailableError("discovery document names a different issuer")
    uri = document.get("jwks_uri")
    if not isinstance(uri, str) or not uri.startswith("https://"):
        raise AuthUnavailableError("discovery document has no https jwks_uri")
    return uri


def parse_jwks(document: dict[str, Any]) -> dict[str, Any]:
    """Map key id to a public key object, skipping everything we do not accept."""
    entries = document.get("keys")
    if not isinstance(entries, list):
        return {}
    keys: dict[str, Any] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        kid, kty = entry.get("kid"), entry.get("kty")
        if not isinstance(kid, str) or not kid or kid in keys:
            continue
        if entry.get("use") not in (None, "sig") or "d" in entry:
            continue
        key: Any
        try:
            if kty == "RSA":
                key = RSAAlgorithm.from_jwk(json.dumps(entry))
                if key.key_size < MIN_RSA_BITS:
                    continue
            elif kty == "EC" and entry.get("crv") == "P-256":
                key = ECAlgorithm.from_jwk(json.dumps(entry))
            else:
                continue
        except (jwt.PyJWTError, ValueError, TypeError):
            continue
        keys[kid] = key
    return keys


class JwksCache:
    """Keys are cached for ``ttl_s``. An unknown key id triggers one re-fetch, and no more than
    one a ``min_refetch_s``, so a flood of bad tokens cannot hammer the issuer. If the issuer
    becomes unreachable the last keys are used for up to ``max_stale_s``, then calls fail."""

    def __init__(
        self,
        source: Callable[[], dict[str, Any]],
        *,
        ttl_s: float = 600,
        min_refetch_s: float = 60,
        max_stale_s: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source = source
        self._ttl = ttl_s
        self._min_refetch = min_refetch_s
        self._max_stale = max_stale_s
        self._clock = clock
        self._keys: dict[str, Any] = {}
        self._good_at: float | None = None
        self._tried_at: float | None = None
        self.fetches = 0

    def _refresh(self, now: float) -> None:
        self._tried_at = now
        self.fetches += 1
        try:
            keys = parse_jwks(self._source())
        except Exception as exc:  # the source may be a network call or in-process code
            if self._good_at is not None and now - self._good_at <= self._max_stale:
                return
            raise AuthUnavailableError("signing keys are unavailable") from exc
        if not keys:
            if self._good_at is not None and now - self._good_at <= self._max_stale:
                return
            raise AuthUnavailableError("the issuer published no usable signing keys")
        self._keys = keys
        self._good_at = now

    def key_for(self, kid: str) -> Any | None:
        now = self._clock()
        expired = self._good_at is None or now - self._good_at > self._ttl
        may_retry = self._tried_at is None or now - self._tried_at >= self._min_refetch
        if expired and (may_retry or not self._keys):
            self._refresh(now)
        if kid in self._keys:
            return self._keys[kid]
        if self._tried_at is None or now - self._tried_at >= self._min_refetch:
            self._refresh(now)
        return self._keys.get(kid)
