"""Hostile-token tests, written before the verifier (ADR-022, docs/phase4-plan.md step 4a)."""

from __future__ import annotations

import time
from typing import Any

import pytest

from eka.auth.jwks import (
    AuthUnavailableError,
    JwksCache,
    discover_jwks_uri,
    fetch_https_json,
    parse_jwks,
)
from eka.auth.verifier import AuthError
from tests.auth_helpers import (
    AUDIENCE,
    ISSUER,
    Clock,
    Source,
    claims,
    ec_key,
    forge_hs256_with_public_key,
    forge_none,
    jwk_of,
    make_verifier,
    rsa_key,
    sign,
)

KEY = rsa_key(0)
OTHER = rsa_key(1)


def verifier(**kwargs: Any) -> Any:
    return make_verifier(Source((KEY, "k1")), **kwargs)[0]


def reason(token: str, v: Any = None) -> str:
    with pytest.raises(AuthError) as info:
        (v or verifier()).verify(token)
    return info.value.reason


# ---- the good paths -------------------------------------------------------------------------


def test_a_valid_rs256_token_becomes_an_identity_with_principals() -> None:
    identity = verifier().verify(sign(claims(), KEY))
    assert identity.subject == "alice" and identity.issuer == ISSUER
    assert identity.principals == {"*", "user:alice", "group:all-staff", "group:hr"}
    assert identity.groups == ("all-staff", "hr") and identity.name == "Alice Morgan"
    assert identity.expires_at > time.time()


def test_a_valid_es256_token_is_accepted() -> None:
    v = make_verifier(Source((ec_key(0), "e1")))[0]
    assert v.verify(sign(claims(), ec_key(0), kid="e1", alg="ES256")).subject == "alice"


def test_a_token_with_no_groups_gets_only_its_user_and_public_access() -> None:
    identity = verifier().verify(sign(claims(groups=None), KEY))
    assert identity.principals == {"*", "user:alice"} and identity.groups == ()


def test_a_little_clock_skew_is_tolerated_but_not_a_lot() -> None:
    now = int(time.time())
    assert verifier().verify(sign(claims(exp=now - 10), KEY)).subject == "alice"
    assert reason(sign(claims(exp=now - 300), KEY)) == "expired"


# ---- standard claim failures ----------------------------------------------------------------


def test_expired_and_not_yet_valid_tokens_are_rejected() -> None:
    now = int(time.time())
    assert reason(sign(claims(exp=now - 3600), KEY)) == "expired"
    assert reason(sign(claims(nbf=now + 3600), KEY)) == "not_yet_valid"
    assert reason(sign(claims(iat=now + 3600), KEY)) == "not_yet_valid"


def test_wrong_issuer_and_wrong_audience_are_rejected() -> None:
    assert reason(sign(claims(iss="https://evil.example"), KEY)) == "issuer"
    assert reason(sign(claims(aud="some-other-api"), KEY)) == "audience"
    assert verifier().verify(sign(claims(aud=["x", AUDIENCE]), KEY)).subject == "alice"


@pytest.mark.parametrize("missing", ["exp", "iat", "sub", "iss", "aud"])
def test_every_required_claim_must_be_present(missing: str) -> None:
    payload = claims()
    del payload[missing]
    assert reason(sign(payload, KEY)) == "claims"


# ---- signature and algorithm attacks --------------------------------------------------------


def test_a_token_signed_by_another_key_under_a_known_kid_is_rejected() -> None:
    assert reason(sign(claims(), OTHER, kid="k1")) == "signature"


def test_alg_none_is_rejected() -> None:
    assert reason(forge_none(claims())) == "algorithm"


def test_the_hmac_with_public_key_confusion_attack_is_rejected() -> None:
    assert reason(forge_hs256_with_public_key(claims(), KEY)) == "algorithm"


def test_algorithms_outside_the_allow_list_are_rejected() -> None:
    assert reason(sign(claims(), KEY, alg="RS512")) == "algorithm"


def test_an_es256_token_cannot_be_checked_against_an_rsa_key() -> None:
    token = sign(claims(), ec_key(0), kid="k1", alg="ES256")  # kid k1 is an RSA key here
    assert reason(token) == "key_type"
    assert reason(sign(claims(), KEY, kid="e1"), make_verifier(Source((ec_key(0), "e1")))[0]) == (
        "key_type"
    )


# ---- header attacks -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        {"jku": "https://evil.example/jwks.json"},
        {"x5u": "https://evil.example/cert.pem"},
        {"jwk": {"kty": "RSA", "n": "AQAB", "e": "AQAB"}},
        {"x5c": ["MIIB"]},
    ],
)
def test_headers_that_tell_us_where_to_find_a_key_are_rejected(header: dict[str, Any]) -> None:
    assert reason(sign(claims(), KEY, headers=header)) == "header"


def test_a_missing_or_empty_kid_is_rejected() -> None:
    assert reason(sign(claims(), KEY, kid=None)) == "kid"
    assert reason(sign(claims(), KEY, kid="")) == "kid"


@pytest.mark.parametrize("garbage", ["", "abc", "a.b.c", "....", "Bearer x", "\x00\x01"])
def test_garbage_is_malformed_not_a_crash(garbage: str) -> None:
    assert reason(garbage) in {"malformed", "token_size"}


def test_oversized_tokens_are_rejected_before_any_cryptography() -> None:
    big = sign(claims(groups=[f"group-{i:040d}" for i in range(400)]), KEY)
    assert len(big) > 8 * 1024
    assert reason(big) == "token_size"


# ---- claim content --------------------------------------------------------------------------


def test_too_many_groups_are_rejected() -> None:
    v = verifier(max_token_bytes=200_000)
    assert reason(sign(claims(groups=[f"g{i}" for i in range(201)]), KEY), v) == "groups"
    assert v.verify(sign(claims(groups=[f"g{i}" for i in range(200)]), KEY)).subject == "alice"


@pytest.mark.parametrize(
    "groups",
    [["user:alice"], ["hr:admin"], ["*"], ["has space"], [""], ["x" * 65], [5], "hr", {"hr": 1}],
)
def test_group_names_that_could_pose_as_other_principals_are_rejected(groups: Any) -> None:
    assert reason(sign(claims(groups=groups), KEY)) == "groups"


@pytest.mark.parametrize("sub", ["", "user:alice", "alice bob", "a" * 129, 7, "../x"])
def test_odd_subjects_are_rejected(sub: Any) -> None:
    assert reason(sign(claims(sub=sub), KEY)) in {"subject", "invalid", "claims"}


def test_errors_never_contain_token_or_claim_content() -> None:
    token = sign(claims(aud="wrong-audience-xyz", sub="mallory"), KEY)
    with pytest.raises(AuthError) as info:
        verifier().verify(token)
    text = f"{info.value!s} {info.value!r}"
    assert token not in text and "mallory" not in text and "wrong-audience-xyz" not in text


# ---- key sets and rotation ------------------------------------------------------------------


def test_an_unknown_kid_causes_one_refetch_then_a_wait_and_rotation_is_picked_up() -> None:
    source, clock = Source((KEY, "k1")), Clock()
    v, cache = make_verifier(source, clock)
    rotated = sign(claims(), OTHER, kid="k2")
    assert reason(rotated, v) == "unknown_key" and source.calls == 1  # first fetch only
    clock.now = 30
    assert reason(rotated, v) == "unknown_key" and source.calls == 1  # too soon to ask again
    source.keys.append((OTHER, "k2"))  # the issuer rotates
    clock.now = 61
    assert v.verify(rotated).subject == "alice" and source.calls == 2
    assert cache.fetches == 2


def test_a_flood_of_unknown_kids_cannot_hammer_the_issuer() -> None:
    source, clock = Source((KEY, "k1")), Clock()
    v, _ = make_verifier(source, clock)
    for i in range(50):
        clock.now = i  # one second apart, all inside the 60 second window
        assert reason(sign(claims(), OTHER, kid=f"bogus-{i}"), v) == "unknown_key"
    assert source.calls == 1


def test_an_unreachable_issuer_fails_closed_with_no_cached_keys() -> None:
    source = Source((KEY, "k1"))
    source.fail = True
    v, _ = make_verifier(source)
    with pytest.raises(AuthUnavailableError):
        v.verify(sign(claims(), KEY))


def test_cached_keys_survive_a_short_outage_but_not_a_long_one() -> None:
    source, clock = Source((KEY, "k1")), Clock()
    v, _ = make_verifier(source, clock)
    assert v.verify(sign(claims(), KEY)).subject == "alice"
    source.fail = True
    clock.now = 700  # past the 10 minute cache lifetime: a refresh is tried and fails
    assert v.verify(sign(claims(), KEY)).subject == "alice"
    clock.now = 4000  # stale for more than an hour
    with pytest.raises(AuthUnavailableError):
        v.verify(sign(claims(), KEY))


def test_only_safe_public_keys_are_loaded_from_a_key_set() -> None:
    good = jwk_of(KEY, "good")
    weak = jwk_of(rsa_key(2, 1024), "weak")
    private = {**jwk_of(KEY, "private"), "d": "AQAB"}
    symmetric = {"kty": "oct", "kid": "sym", "k": "c2VjcmV0"}
    encryption = {**jwk_of(KEY, "enc"), "use": "enc"}
    p384 = {"kty": "EC", "crv": "P-384", "kid": "p384", "x": "AQ", "y": "AQ"}
    no_kid = {k: v for k, v in jwk_of(KEY, "x").items() if k != "kid"}
    duplicate = jwk_of(OTHER, "good")
    doc = {"keys": [good, weak, private, symmetric, encryption, p384, no_kid, duplicate, "junk", 7]}
    keys = parse_jwks(doc)
    assert set(keys) == {"good"}
    # the first of two entries sharing a kid wins
    assert keys["good"].public_numbers().n == KEY.public_key().public_numbers().n
    assert parse_jwks({"keys": "nope"}) == {} and parse_jwks({}) == {}


def test_an_empty_key_set_is_unavailable_not_trusted() -> None:
    cache = JwksCache(lambda: {"keys": []})
    with pytest.raises(AuthUnavailableError):
        cache.key_for("k1")


# ---- discovery ------------------------------------------------------------------------------


def test_discovery_requires_the_document_to_name_the_issuer_and_an_https_key_url() -> None:
    def doc(**over: Any) -> Any:
        base = {"issuer": ISSUER, "jwks_uri": f"{ISSUER}/jwks"}
        return lambda url: {**base, **over}

    assert discover_jwks_uri(ISSUER, doc()) == f"{ISSUER}/jwks"
    with pytest.raises(AuthUnavailableError, match="different issuer"):
        discover_jwks_uri(ISSUER, doc(issuer="https://other.example"))
    with pytest.raises(AuthUnavailableError, match="https jwks_uri"):
        discover_jwks_uri(ISSUER, doc(jwks_uri="http://idp.example.test/jwks"))
    with pytest.raises(AuthUnavailableError, match="https jwks_uri"):
        discover_jwks_uri(ISSUER, doc(jwks_uri=None))


def test_discovery_asks_the_well_known_path_of_the_issuer() -> None:
    seen: list[str] = []

    def get(url: str) -> dict[str, Any]:
        seen.append(url)
        return {"issuer": ISSUER, "jwks_uri": f"{ISSUER}/jwks"}

    discover_jwks_uri(ISSUER, get)
    assert seen == [f"{ISSUER}/.well-known/openid-configuration"]


def test_issuer_documents_are_only_fetched_over_https() -> None:
    with pytest.raises(AuthUnavailableError, match="https"):
        fetch_https_json("http://idp.example.test/jwks")
    with pytest.raises(AuthUnavailableError, match="https"):
        fetch_https_json("file:///etc/passwd")
