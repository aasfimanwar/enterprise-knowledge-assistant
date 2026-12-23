"""Tokens signed offline: the server checks them with a public key set and can mint nothing."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from eka.auth.offline_issuer import JWKS_NAME, MAX_TTL_S, PRIVATE_NAME, generate_keypair, mint
from eka.auth.setup import build_auth
from eka.auth.verifier import AuthError
from eka.config import Settings
from eka.principals import load_directory, principals_for

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
ISSUER = "https://demo.example/issuer"
DIRECTORY = load_directory(CORPUS / "principals.json")


def server(jwks: Path, issuer: str = ISSUER, audience: str = "eka-api") -> object:
    settings = Settings(
        _env_file=None,
        oidc_issuer=issuer,
        oidc_audience=audience,
        oidc_jwks_file=jwks,
    )
    verifier, dev = build_auth(settings)
    assert dev is None  # nothing on the server can mint a token
    return verifier


def token(keys: Path, user: str = "bob", ttl: int = 3600, **kw: object) -> str:
    return mint(
        keys / PRIVATE_NAME,
        keys / JWKS_NAME,
        issuer=ISSUER,
        audience="eka-api",
        directory=DIRECTORY,
        user_id=user,
        ttl_s=ttl,
        **kw,  # type: ignore[arg-type]
    )


def test_a_minted_token_is_accepted_with_the_users_real_access(tmp_path: Path) -> None:
    generate_keypair(tmp_path)
    verifier = server(tmp_path / JWKS_NAME)
    identity = verifier.verify(token(tmp_path, "bob"))  # type: ignore[attr-defined]
    assert identity.subject == "bob"
    assert identity.principals == principals_for(DIRECTORY.get("bob"))


def test_the_private_key_is_owner_only_and_the_public_set_has_no_private_parts(
    tmp_path: Path,
) -> None:
    private, jwks = generate_keypair(tmp_path)
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    (key,) = json.loads(jwks.read_text())["keys"]
    assert key["kty"] == "RSA" and key["kid"].startswith("demo-")
    assert not {"d", "p", "q", "dp", "dq", "qi"} & set(key)


def test_a_key_is_never_overwritten_by_accident(tmp_path: Path) -> None:
    generate_keypair(tmp_path)
    with pytest.raises(FileExistsError):
        generate_keypair(tmp_path)


def test_expired_wrong_audience_wrong_issuer_and_foreign_keys_are_refused(tmp_path: Path) -> None:
    generate_keypair(tmp_path)
    jwks = tmp_path / JWKS_NAME
    good = token(tmp_path)
    expired = token(tmp_path, now=lambda: 1_000_000.0)
    assert server(jwks).verify(good)  # type: ignore[attr-defined]
    with pytest.raises(AuthError):
        server(jwks).verify(expired)  # type: ignore[attr-defined]
    with pytest.raises(AuthError):
        server(jwks, audience="another-api").verify(good)  # type: ignore[attr-defined]
    with pytest.raises(AuthError):
        server(jwks, issuer="https://someone-else.example").verify(good)  # type: ignore[attr-defined]
    other = tmp_path / "other"
    generate_keypair(other)
    forged = mint(
        other / PRIVATE_NAME,
        other / JWKS_NAME,
        issuer=ISSUER,
        audience="eka-api",
        directory=DIRECTORY,
        user_id="bob",
        ttl_s=3600,
    )
    with pytest.raises(AuthError):
        server(jwks).verify(forged)  # type: ignore[attr-defined]


def test_lifetimes_are_bounded_and_only_directory_users_get_tokens(tmp_path: Path) -> None:
    generate_keypair(tmp_path)
    for bad in (0, 59, MAX_TTL_S + 1):
        with pytest.raises(ValueError):
            token(tmp_path, ttl=bad)
    with pytest.raises(KeyError):
        token(tmp_path, user="mallory")


def test_a_missing_or_broken_key_set_stops_the_server_from_starting(tmp_path: Path) -> None:
    from eka.auth.setup import AuthConfigError

    for path in (tmp_path / "nope.json", tmp_path / "bad.json"):
        if path.name == "bad.json":
            path.write_text("not json")
        with pytest.raises(AuthConfigError):
            build_auth(Settings(_env_file=None, oidc_issuer=ISSUER, oidc_jwks_file=path))
