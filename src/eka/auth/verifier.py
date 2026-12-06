"""Validate an access token and turn it into an identity with access principals.

The verifier knows nothing about which issuer minted a token. It checks the signature against the
issuer's published keys and the standard claims, accepts only RS256 and ES256, and fails closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from eka.auth.jwks import AuthUnavailableError, JwksCache
from eka.documents import PUBLIC_PRINCIPAL

__all__ = ["AuthError", "AuthUnavailableError", "Identity", "TokenVerifier"]

ALLOWED_ALGORITHMS = ("RS256", "ES256")
# A token header may never tell us where to find or how to trust a key.
FORBIDDEN_HEADERS = frozenset({"jku", "x5u", "jwk", "x5c"})
SUBJECT = re.compile(r"^[A-Za-z0-9._@-]{1,128}$")
GROUP = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
MAX_TOKEN_BYTES = 8 * 1024
MAX_GROUPS = 200
REQUIRED_CLAIMS = ["exp", "iat", "sub", "iss", "aud"]


class AuthError(Exception):
    """The token is not acceptable. ``reason`` is a short code, never token content."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Identity:
    subject: str
    principals: frozenset[str]
    groups: tuple[str, ...]
    issuer: str
    expires_at: int
    name: str | None


class TokenVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks: JwksCache,
        leeway_s: int = 30,
        max_token_bytes: int = MAX_TOKEN_BYTES,
        max_groups: int = MAX_GROUPS,
    ) -> None:
        self.issuer = issuer
        self.audience = audience
        self.jwks = jwks
        self.leeway_s = leeway_s
        self.max_token_bytes = max_token_bytes
        self.max_groups = max_groups

    def verify(self, token: str) -> Identity:
        if not token or len(token.encode("utf-8", "replace")) > self.max_token_bytes:
            raise AuthError("token_size")
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthError("malformed") from exc
        if header.get("alg") not in ALLOWED_ALGORITHMS:
            raise AuthError("algorithm")
        if FORBIDDEN_HEADERS & header.keys():
            raise AuthError("header")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise AuthError("kid")
        key = self.jwks.key_for(kid)  # may raise AuthUnavailableError: the caller answers 503
        if key is None:
            raise AuthError("unknown_key")
        # An RS256 token needs an RSA key and an ES256 token an EC key; anything else is a forgery
        # attempt or a misconfigured issuer, and must not reach the signature code.
        expected = rsa.RSAPublicKey if header["alg"] == "RS256" else ec.EllipticCurvePublicKey
        if not isinstance(key, expected):
            raise AuthError("key_type")
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=[header["alg"]],
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway_s,
                options={"require": REQUIRED_CLAIMS},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthError("expired") from exc
        except jwt.ImmatureSignatureError as exc:
            raise AuthError("not_yet_valid") from exc
        except jwt.InvalidAudienceError as exc:
            raise AuthError("audience") from exc
        except jwt.InvalidIssuerError as exc:
            raise AuthError("issuer") from exc
        except jwt.InvalidSignatureError as exc:
            raise AuthError("signature") from exc
        except jwt.MissingRequiredClaimError as exc:
            raise AuthError("claims") from exc
        except (jwt.PyJWTError, TypeError, ValueError) as exc:
            raise AuthError("invalid") from exc
        return self._identity(claims)

    def _identity(self, claims: dict[str, object]) -> Identity:
        subject = claims.get("sub")
        if not isinstance(subject, str) or not SUBJECT.match(subject):
            raise AuthError("subject")
        raw_groups = claims.get("groups", [])
        if not isinstance(raw_groups, list) or len(raw_groups) > self.max_groups:
            raise AuthError("groups")
        groups: list[str] = []
        for group in raw_groups:
            if not isinstance(group, str) or not GROUP.match(group):
                raise AuthError("groups")
            groups.append(group)
        name = claims.get("name")
        exp = claims["exp"]
        return Identity(
            subject=subject,
            principals=frozenset(
                {PUBLIC_PRINCIPAL, f"user:{subject}", *(f"group:{g}" for g in groups)}
            ),
            groups=tuple(sorted(set(groups))),
            issuer=self.issuer,
            expires_at=int(exp) if isinstance(exp, int | float) else 0,
            name=name[:128] if isinstance(name, str) else None,
        )
