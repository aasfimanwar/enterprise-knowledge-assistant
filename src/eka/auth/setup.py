"""Build the verifier (and, when enabled, the dev issuer) from settings."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from eka.auth.dev_issuer import DevIssuer
from eka.auth.jwks import JwksCache, discover_jwks_uri, fetch_https_json
from eka.auth.verifier import TokenVerifier
from eka.config import Settings
from eka.principals import Directory


class AuthConfigError(Exception):
    """Authentication is not configured, so the service must not start."""


def build_auth(
    settings: Settings,
    directory: Directory | None = None,
    get: Callable[[str], dict[str, Any]] = fetch_https_json,
) -> tuple[TokenVerifier, DevIssuer | None]:
    if settings.dev_issuer:
        if directory is None:
            raise AuthConfigError("the dev issuer needs the user directory")
        base = (settings.oidc_issuer or "http://localhost:8000/dev-issuer").rstrip("/")
        issuer = DevIssuer(
            base, settings.oidc_audience, directory, ttl_s=settings.dev_issuer_token_ttl_s
        )
        cache = JwksCache(issuer.jwks)  # in-process: no network call to ourselves
        return TokenVerifier(
            issuer=issuer.issuer, audience=settings.oidc_audience, jwks=cache
        ), issuer
    if not settings.oidc_issuer:
        raise AuthConfigError("set EKA_OIDC_ISSUER (or EKA_DEV_ISSUER=1 for local development)")
    if settings.oidc_jwks_file is not None:
        try:
            static = json.loads(settings.oidc_jwks_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AuthConfigError(
                f"cannot read the key set {settings.oidc_jwks_file}: {exc}"
            ) from exc
        return TokenVerifier(
            issuer=settings.oidc_issuer,
            audience=settings.oidc_audience,
            jwks=JwksCache(lambda: static),
        ), None
    jwks_uri = settings.oidc_jwks_uri or discover_jwks_uri(settings.oidc_issuer, get)
    cache = JwksCache(lambda: get(jwks_uri))
    verifier = TokenVerifier(
        issuer=settings.oidc_issuer, audience=settings.oidc_audience, jwks=cache
    )
    return verifier, None
