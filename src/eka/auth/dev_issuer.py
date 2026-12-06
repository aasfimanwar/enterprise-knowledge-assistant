"""A development OIDC issuer for tests, local runs and a clearly labelled demo (ADR-022).

It has no passwords: anyone who can reach ``/token`` can become any directory user. It exists so
the API can be exercised end to end with real signed tokens, not to protect anything. It stays off
unless explicitly enabled, and every response says what it is.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import APIRouter, HTTPException, Response
from jwt.algorithms import RSAAlgorithm
from pydantic import BaseModel, Field

from eka.principals import Directory

WARNING = "development issuer: not for production"
HEADER = "X-EKA-Dev-Issuer"


@dataclass(frozen=True)
class MintedToken:
    access_token: str
    expires_in: int
    subject: str


class DevIssuer:
    def __init__(
        self,
        issuer: str,
        audience: str,
        directory: Directory,
        ttl_s: int = 900,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.audience = audience
        self.directory = directory
        self.ttl_s = ttl_s
        self._now = now
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        numbers = self._key.public_key().public_numbers()
        self.kid = "dev-" + hashlib.sha256(str(numbers.n).encode()).hexdigest()[:12]

    def jwks(self) -> dict[str, Any]:
        jwk = RSAAlgorithm.to_jwk(self._key.public_key(), as_dict=True)
        return {"keys": [{**jwk, "kid": self.kid, "use": "sig", "alg": "RS256"}]}

    def discovery(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "jwks_uri": f"{self.issuer}/jwks.json",
            "token_endpoint": f"{self.issuer}/token",
            "id_token_signing_alg_values_supported": ["RS256"],
            "subject_types_supported": ["public"],
        }

    def mint(self, user_id: str) -> MintedToken:
        user = self.directory.get(user_id)  # KeyError for an unknown user
        now = int(self._now())
        claims = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": user.user_id,
            "name": user.display_name,
            "groups": list(user.groups),
            "iat": now,
            "nbf": now,
            "exp": now + self.ttl_s,
        }
        token = jwt.encode(
            claims, self._key, algorithm="RS256", headers={"kid": self.kid, "typ": "JWT"}
        )
        return MintedToken(token, self.ttl_s, user.user_id)


class TokenRequest(BaseModel):
    user: str = Field(min_length=1, max_length=64)


def build_router(issuer: DevIssuer) -> APIRouter:
    """Mount this under the issuer's path (for example ``/dev-issuer``)."""
    router = APIRouter()

    def mark(response: Response) -> None:
        response.headers[HEADER] = "not-for-production"

    @router.get("/.well-known/openid-configuration")
    def discovery(response: Response) -> dict[str, Any]:
        mark(response)
        return issuer.discovery()

    @router.get("/jwks.json")
    def jwks(response: Response) -> dict[str, Any]:
        mark(response)
        return issuer.jwks()

    @router.post("/token")
    def token(body: TokenRequest, response: Response) -> dict[str, Any]:
        mark(response)
        try:
            minted = issuer.mint(body.user)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown user") from None
        return {
            "access_token": minted.access_token,
            "token_type": "Bearer",
            "expires_in": minted.expires_in,
            "warning": WARNING,
        }

    return router
