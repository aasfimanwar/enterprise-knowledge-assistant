"""Tokens signed offline by the owner, for a demo that has no identity provider (ADR-029).

The private key never goes on the server. The server holds only the public key set and checks
signatures like it would for any issuer. Nobody can mint a token by asking the server for one: the
owner runs ``eka auth mint`` on their own machine and hands the token to a named person, with a
short life. Losing a token costs at most its remaining minutes; losing the private key means
rotating the key set on the server.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from eka.principals import Directory

MAX_TTL_S = 7 * 24 * 3600
PRIVATE_NAME = "demo-signing-key.pem"
JWKS_NAME = "demo-jwks.json"


def generate_keypair(directory: Path) -> tuple[Path, Path]:
    """Write a new private key (owner-only file) and the matching public key set."""
    directory.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    private = directory / PRIVATE_NAME
    jwks = directory / JWKS_NAME
    for path in (private, jwks):
        if path.exists():
            raise FileExistsError(f"{path} exists; delete it deliberately to rotate")
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    fd = os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(pem)
    numbers = key.public_key().public_numbers()
    kid = "demo-" + hashlib.sha256(str(numbers.n).encode()).hexdigest()[:12]
    jwk = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwks.write_text(
        json.dumps({"keys": [{**jwk, "kid": kid, "use": "sig", "alg": "RS256"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return private, jwks


def mint(
    private_key: Path,
    jwks_file: Path,
    *,
    issuer: str,
    audience: str,
    directory: Directory,
    user_id: str,
    ttl_s: int,
    now: Callable[[], float] = time.time,
) -> str:
    if not 60 <= ttl_s <= MAX_TTL_S:
        raise ValueError(f"a token must live between 60 seconds and {MAX_TTL_S // 86400} days")
    user = directory.get(user_id)  # KeyError for a user who is not in the directory
    kid = json.loads(jwks_file.read_text(encoding="utf-8"))["keys"][0]["kid"]
    key = serialization.load_pem_private_key(private_key.read_bytes(), password=None)
    issued = int(now())
    claims: dict[str, Any] = {
        "iss": issuer.rstrip("/"),
        "aud": audience,
        "sub": user.user_id,
        "name": user.display_name,
        "groups": list(user.groups),
        "iat": issued,
        "nbf": issued,
        "exp": issued + ttl_s,
    }
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid, "typ": "JWT"})  # type: ignore[arg-type]
