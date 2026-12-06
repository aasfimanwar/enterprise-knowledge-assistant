from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eka.auth.dev_issuer import HEADER, DevIssuer, build_router
from eka.auth.jwks import JwksCache, parse_jwks
from eka.auth.setup import AuthConfigError, build_auth
from eka.auth.verifier import AuthError, TokenVerifier
from eka.config import Settings
from eka.principals import Directory, load_directory, principals_for
from tests.auth_helpers import AUDIENCE, ISSUER, claims, jwk_of, rsa_key, sign

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
ISSUER_URL = "http://localhost:8000/dev-issuer"


@pytest.fixture(scope="module")
def directory() -> Directory:
    return load_directory(CORPUS / "principals.json")


@pytest.fixture(scope="module")
def issuer(directory: Directory) -> DevIssuer:
    return DevIssuer(ISSUER_URL, AUDIENCE, directory)


def verifier_for(issuer: DevIssuer) -> TokenVerifier:
    return TokenVerifier(issuer=issuer.issuer, audience=AUDIENCE, jwks=JwksCache(issuer.jwks))


def test_every_directory_user_gets_exactly_the_principals_the_acl_code_expects(
    issuer: DevIssuer, directory: Directory
) -> None:
    v = verifier_for(issuer)
    for user_id, user in directory.users.items():
        identity = v.verify(issuer.mint(user_id).access_token)
        assert identity.principals == principals_for(user), user_id
        assert identity.subject == user_id


def test_minting_for_an_unknown_user_fails(issuer: DevIssuer) -> None:
    with pytest.raises(KeyError, match="unknown user"):
        issuer.mint("mallory")


def test_tokens_live_fifteen_minutes_by_default_and_follow_the_clock(directory: Directory) -> None:
    now = [1_800_000_000.0]
    short = DevIssuer(ISSUER_URL, AUDIENCE, directory, ttl_s=60, now=lambda: now[0])
    minted = short.mint("bob")
    assert minted.expires_in == 60
    import jwt

    decoded = jwt.decode(minted.access_token, options={"verify_signature": False})
    assert decoded["exp"] - decoded["iat"] == 60 and decoded["iat"] == 1_800_000_000
    assert DevIssuer(ISSUER_URL, AUDIENCE, directory).ttl_s == 900


def test_the_published_key_set_has_no_private_material_and_loads(issuer: DevIssuer) -> None:
    document = issuer.jwks()
    (entry,) = document["keys"]
    assert not {"d", "p", "q", "dp", "dq", "qi"} & entry.keys()
    assert entry["kid"] == issuer.kid and entry["alg"] == "RS256" and entry["use"] == "sig"
    assert set(parse_jwks(document)) == {issuer.kid}


def test_a_token_from_a_different_issuer_instance_is_rejected(
    issuer: DevIssuer, directory: Directory
) -> None:
    other = DevIssuer(ISSUER_URL, AUDIENCE, directory)  # same name, different key
    with pytest.raises(AuthError):
        verifier_for(issuer).verify(other.mint("alice").access_token)


@pytest.fixture
def client(issuer: DevIssuer) -> TestClient:
    app = FastAPI()
    app.include_router(build_router(issuer), prefix="/dev-issuer")
    return TestClient(app)


def test_discovery_names_the_issuer_and_points_at_its_own_keys(
    client: TestClient, issuer: DevIssuer
) -> None:
    response = client.get("/dev-issuer/.well-known/openid-configuration")
    body = response.json()
    assert response.status_code == 200 and body["issuer"] == issuer.issuer
    assert body["jwks_uri"] == f"{issuer.issuer}/jwks.json"
    assert response.headers[HEADER] == "not-for-production"


def test_the_token_endpoint_issues_a_verifiable_token_and_labels_itself(
    client: TestClient, issuer: DevIssuer
) -> None:
    response = client.post("/dev-issuer/token", json={"user": "alice"})
    body = response.json()
    assert response.status_code == 200 and body["token_type"] == "Bearer"  # noqa: S105
    assert "not for production" in body["warning"] and response.headers[HEADER]
    assert verifier_for(issuer).verify(body["access_token"]).subject == "alice"
    assert client.get("/dev-issuer/jwks.json").json() == issuer.jwks()


def test_the_token_endpoint_rejects_unknown_users_and_bad_requests(client: TestClient) -> None:
    assert client.post("/dev-issuer/token", json={"user": "mallory"}).status_code == 404
    assert client.post("/dev-issuer/token", json={}).status_code == 422
    assert client.post("/dev-issuer/token", json={"user": "x" * 100}).status_code == 422
    assert client.get("/dev-issuer/token").status_code == 405


# ---- build_auth -----------------------------------------------------------------------------


def settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_dev_issuer_mode_verifies_its_own_tokens_without_any_network_call(
    directory: Directory,
) -> None:
    verifier, dev = build_auth(settings(dev_issuer=True), directory)
    assert dev is not None and verifier.issuer == dev.issuer == ISSUER_URL
    assert verifier.verify(dev.mint("gina").access_token).principals == principals_for(
        directory.get("gina")
    )


def test_dev_issuer_mode_needs_the_directory(directory: Directory) -> None:
    with pytest.raises(AuthConfigError, match="directory"):
        build_auth(settings(dev_issuer=True), None)


def test_with_no_issuer_configured_the_service_refuses_to_start() -> None:
    with pytest.raises(AuthConfigError, match="EKA_OIDC_ISSUER"):
        build_auth(settings())


def test_a_real_issuer_is_discovered_and_its_keys_are_used() -> None:
    key = rsa_key(0)
    seen: list[str] = []

    def get(url: str) -> dict[str, Any]:
        seen.append(url)
        if url.endswith("/.well-known/openid-configuration"):
            return {"issuer": ISSUER, "jwks_uri": f"{ISSUER}/keys"}
        return {"keys": [jwk_of(key, "k1")]}

    verifier, dev = build_auth(settings(oidc_issuer=ISSUER), None, get)
    assert dev is None
    assert verifier.verify(sign(claims(), key)).subject == "alice"
    assert seen == [f"{ISSUER}/.well-known/openid-configuration", f"{ISSUER}/keys"]
