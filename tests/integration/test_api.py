"""The query service end to end, offline: real tokens, real filtering, hashing embedder."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eka.api.audit import question_hash
from eka.api.main import create_app
from eka.api.runtime import Runtime, build_runtime
from eka.api.security import RateLimiter
from eka.auth.dev_issuer import DevIssuer
from eka.auth.jwks import JwksCache
from eka.auth.verifier import TokenVerifier
from eka.config import Settings, load_profile
from eka.evals.metrics import AccessOracle
from eka.principals import load_directory
from eka.retrieval.factory import build_retriever
from tests.auth_helpers import AUDIENCE, Clock
from tests.helpers import Stack

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "synthetic"
TRUTH = ROOT / "corpus" / "ground_truth"
ISSUER_URL = "http://localhost:8000/dev-issuer"
LEAVE = "How many days of annual leave do UK employees get?"
SALARY = "What is the maximum of the Director salary band?"
RESTRICTED = "hr/restricted/executive-compensation-bands.docx"


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    s = Stack(CORPUS, source="synthetic")
    s.run()
    yield s
    s.close()


@pytest.fixture(scope="module")
def directory() -> Any:
    return load_directory(CORPUS / "principals.json")


def make_runtime(stack: Stack, directory: Any, **kwargs: Any) -> Runtime:
    issuer = DevIssuer(ISSUER_URL, AUDIENCE, directory)
    verifier = TokenVerifier(issuer=issuer.issuer, audience=AUDIENCE, jwks=JwksCache(issuer.jwks))
    retriever = build_retriever(
        "hybrid",
        embedder=stack.embedder,
        store=stack.store,
        state=stack.state,
        profile="hashing",
        data_dir=Path("."),
    )
    defaults: dict[str, Any] = {
        "profile": load_profile(Settings(_env_file=None, profile="lite")),
        "verifier": verifier,
        "dev_issuer": issuer,
        "retriever": retriever,
        "retriever_name": "hybrid",
        "limiter": RateLimiter(rate_per_min=1_000_000, burst=1_000_000),
        "max_concurrent": 2,
    }
    return Runtime(**{**defaults, **kwargs})


@pytest.fixture
def runtime(stack: Stack, directory: Any) -> Runtime:
    return make_runtime(stack, directory)


def client_for(runtime: Runtime, **kwargs: Any) -> TestClient:
    app = create_app(Settings(_env_file=None, profile="lite"), runtime)
    return TestClient(app, **kwargs)


def bearer(runtime: Runtime, user: str) -> dict[str, str]:
    assert runtime.dev_issuer is not None
    return {"Authorization": f"Bearer {runtime.dev_issuer.mint(user).access_token}"}


def ask(client: TestClient, headers: dict[str, str], question: str = LEAVE, **body: Any) -> Any:
    return client.post("/v1/query", json={"question": question, **body}, headers=headers)


# ---- authentication -------------------------------------------------------------------------


def test_whoami_reports_what_the_token_grants(runtime: Runtime) -> None:
    client = client_for(runtime)
    body = client.get("/v1/whoami", headers=bearer(runtime, "alice")).json()
    assert body["subject"] == "alice" and "*" in body["principals"]
    assert "user:alice" in body["principals"] and body["issuer"] == ISSUER_URL
    assert body["expires_at"] > time.time()


@pytest.mark.parametrize("path", ["/v1/whoami", "/v1/query"])
def test_no_token_is_401_with_a_challenge(runtime: Runtime, path: str) -> None:
    client = client_for(runtime)
    response = (
        client.get(path) if path.endswith("whoami") else client.post(path, json={"question": "q"})
    )
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["error"] == "missing_token"


@pytest.mark.parametrize("header", ["Basic dXNlcjpwYXNz", "Bearer", "token abc", "Bearer a b"])
def test_other_authorization_schemes_are_treated_as_missing(runtime: Runtime, header: str) -> None:
    response = client_for(runtime).get("/v1/whoami", headers={"Authorization": header})
    assert response.status_code == 401 and response.json()["error"] == "missing_token"


def test_a_bad_token_is_401_and_is_never_echoed(runtime: Runtime) -> None:
    client = client_for(runtime)
    junk = "not.a.realtoken-SECRET-MARKER"
    response = client.get("/v1/whoami", headers={"Authorization": f"Bearer {junk}"})
    assert response.status_code == 401 and response.json()["error"] == "invalid_token"
    assert 'error="invalid_token"' in response.headers["WWW-Authenticate"]
    assert "SECRET-MARKER" not in response.text and "SECRET-MARKER" not in str(response.headers)


def test_an_expired_token_is_401(runtime: Runtime) -> None:
    assert runtime.dev_issuer is not None
    runtime.dev_issuer._now = lambda: time.time() - 3600
    response = client_for(runtime).get("/v1/whoami", headers=bearer(runtime, "bob"))
    assert response.status_code == 401


def test_a_token_from_another_issuer_is_401(runtime: Runtime, directory: Any) -> None:
    other = DevIssuer(ISSUER_URL, AUDIENCE, directory)
    token = other.mint("alice").access_token
    response = client_for(runtime).get("/v1/whoami", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_the_dev_issuer_is_mounted_and_its_tokens_work_end_to_end(runtime: Runtime) -> None:
    client = client_for(runtime)
    token = client.post("/dev-issuer/token", json={"user": "carol"}).json()["access_token"]
    response = client.get("/v1/whoami", headers={"Authorization": f"Bearer {token}"})
    assert response.json()["subject"] == "carol"


def test_unreachable_signing_keys_fail_closed_with_503(stack: Stack, directory: Any) -> None:
    def broken() -> dict[str, Any]:
        raise ConnectionError("issuer down")

    verifier = TokenVerifier(issuer=ISSUER_URL, audience=AUDIENCE, jwks=JwksCache(broken))
    runtime = make_runtime(stack, directory, verifier=verifier)
    token = DevIssuer(ISSUER_URL, AUDIENCE, directory).mint("bob").access_token
    response = client_for(runtime).get("/v1/whoami", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 503 and response.json()["error"] == "auth_unavailable"


def test_with_no_verifier_nothing_is_served(stack: Stack, directory: Any) -> None:
    runtime = make_runtime(stack, directory, verifier=None, problems=["authentication: not set"])
    client = client_for(runtime)
    assert client.get("/v1/whoami", headers={"Authorization": "Bearer x"}).status_code == 503
    assert client.get("/readyz").status_code == 503


# ---- retrieval and access -------------------------------------------------------------------


def test_a_query_returns_filtered_chunks_with_request_metadata(runtime: Runtime) -> None:
    client = client_for(runtime)
    response = ask(client, bearer(runtime, "bob"))
    body = response.json()
    assert response.status_code == 200
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert body["retrieval"]["retriever"] == "hybrid" and body["retrieval"]["chunks"]
    first = body["retrieval"]["chunks"][0]
    assert first["n"] == 1 and first["is_current"] is True
    assert {"chunk_id", "doc_id", "uri", "title", "locator", "version", "score", "text"} <= set(
        first
    )


def test_request_ids_are_ours_and_unique(runtime: Runtime) -> None:
    client = client_for(runtime)
    headers = {**bearer(runtime, "bob"), "X-Request-ID": "attacker\nforged-line"}
    ids = {ask(client, headers).headers["X-Request-ID"] for _ in range(3)}
    assert len(ids) == 3 and all("attacker" not in i and len(i) == 32 for i in ids)


def test_only_people_in_the_right_group_see_the_restricted_document(runtime: Runtime) -> None:
    client = client_for(runtime)

    def uris(user: str) -> list[str]:
        resp = ask(client, bearer(runtime, user), SALARY, top_k=10)
        return [c["uri"] for c in resp.json()["retrieval"]["chunks"]]

    assert RESTRICTED in uris("alice")
    assert RESTRICTED not in uris("bob") and RESTRICTED not in uris("gina")


def test_no_user_can_reach_a_document_the_oracle_forbids_through_the_api(
    runtime: Runtime, directory: Any
) -> None:
    facts = [
        json.loads(line)
        for line in (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample = [f for i, f in enumerate(facts) if f["kind"] == "restricted" or i % 4 == 0]
    oracle = AccessOracle(CORPUS / "manifest.jsonl", directory)
    client = client_for(runtime)
    checked = 0
    for user in directory.users:
        headers = bearer(runtime, user)
        for fact in sample:
            response = ask(client, headers, fact["question"], top_k=10)
            assert response.status_code == 200, (user, fact["id"])
            returned = [c["uri"] for c in response.json()["retrieval"]["chunks"]]
            assert oracle.leaked(returned, user) == [], (user, fact["id"])
            checked += len(returned)
    assert checked > 1500


# ---- request validation and limits ----------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "ok", "top_k": 0},
        {"question": "ok", "top_k": 11},
        {"question": "ok", "include_superseded": True},
        {"question": 5},
    ],
)
def test_malformed_requests_are_422(runtime: Runtime, payload: dict[str, Any]) -> None:
    response = client_for(runtime).post("/v1/query", json=payload, headers=bearer(runtime, "bob"))
    assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_validation_errors_do_not_echo_what_was_sent(runtime: Runtime) -> None:
    response = ask(client_for(runtime), bearer(runtime, "bob"), "ECHO-MARKER-123", top_k=99)
    assert response.status_code == 422 and "ECHO-MARKER-123" not in response.text


def test_a_declared_oversize_body_is_413(runtime: Runtime) -> None:
    client = client_for(runtime)
    big = json.dumps({"question": "x" * 9000})
    response = client.post(
        "/v1/query",
        content=big,
        headers={**bearer(runtime, "bob"), "Content-Type": "application/json"},
    )
    assert response.status_code == 413 and response.json()["error"] == "request_too_large"
    assert "X-Request-ID" in response.headers


def test_an_oversize_body_with_no_declared_length_is_413_too(runtime: Runtime) -> None:
    client = client_for(runtime)

    def chunks() -> Iterator[bytes]:
        yield b'{"question": "'
        for _ in range(4):
            yield b"x" * 4096
        yield b'"}'

    response = client.post(
        "/v1/query",
        content=chunks(),
        headers={**bearer(runtime, "bob"), "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_the_per_user_rate_limit_returns_429_with_retry_after(stack: Stack, directory: Any) -> None:
    clock = Clock()
    limiter = RateLimiter(rate_per_min=60, burst=2, clock=clock)
    runtime = make_runtime(stack, directory, limiter=limiter)
    client = client_for(runtime)
    bob, carol = bearer(runtime, "bob"), bearer(runtime, "carol")
    assert [ask(client, bob).status_code for _ in range(2)] == [200, 200]
    limited = ask(client, bob)
    assert limited.status_code == 429 and limited.json()["error"] == "rate_limited"
    assert int(limited.headers["Retry-After"]) >= 1
    assert ask(client, carol).status_code == 200  # another user is unaffected
    clock.now = 2.0
    assert ask(client, bob).status_code == 200


def test_too_many_concurrent_queries_get_429_busy(runtime: Runtime) -> None:
    client = client_for(runtime)
    assert runtime.slots.acquire(blocking=False) and runtime.slots.acquire(blocking=False)
    busy = ask(client, bearer(runtime, "bob"))
    assert busy.status_code == 429 and busy.json()["error"] == "busy"
    runtime.slots.release()
    runtime.slots.release()
    assert ask(client, bearer(runtime, "bob")).status_code == 200


# ---- fail closed ----------------------------------------------------------------------------


def test_a_retrieval_failure_is_503_with_no_partial_results(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken:
        def retrieve(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("store exploded: SECRET-DETAIL")

    runtime = make_runtime(stack, directory, retriever=Broken())
    caplog.set_level(logging.INFO, logger="eka.audit")
    response = ask(client_for(runtime), bearer(runtime, "bob"))
    assert response.status_code == 503 and response.json()["error"] == "retrieval_unavailable"
    assert "retrieval" not in response.json() and "SECRET-DETAIL" not in response.text
    events = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"]
    assert events[-1]["outcome"] == "error:retrieval"


def test_an_unexpected_error_is_a_generic_500(runtime: Runtime) -> None:
    def boom(_subject: str) -> tuple[bool, float]:
        raise RuntimeError("boom-SECRET")

    runtime.limiter.allow = boom  # type: ignore[method-assign,assignment]
    client = client_for(runtime, raise_server_exceptions=False)
    response = ask(client, bearer(runtime, "bob"))
    assert response.status_code == 500 and response.json()["error"] == "internal"
    assert "boom-SECRET" not in response.text and response.json()["request_id"]


def test_a_service_that_is_not_ready_says_why_and_serves_nothing(
    stack: Stack, directory: Any
) -> None:
    runtime = make_runtime(stack, directory, problems=["index: none for profile 'lite'"])
    client = client_for(runtime)
    ready = client.get("/readyz")
    assert ready.status_code == 503 and ready.json()["problems"] == [
        "index: none for profile 'lite'"
    ]
    response = ask(client, bearer(runtime, "bob"))
    assert response.status_code == 503 and response.json()["error"] == "not_ready"


def test_a_ready_service_reports_it_and_healthz_always_answers(runtime: Runtime) -> None:
    client = client_for(runtime)
    assert client.get("/readyz").json() == {"status": "ready", "retriever": "hybrid"}
    assert client.get("/healthz").json()["status"] == "ok"


# ---- audit ----------------------------------------------------------------------------------


def test_each_query_leaves_one_audit_event_without_the_question_or_the_token(
    runtime: Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    headers = bearer(runtime, "bob")
    question = "How many days of annual leave do UK employees get? UNIQUE-QUESTION-TEXT"
    response = ask(client_for(runtime), headers, question)
    events = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"]
    assert len(events) == 1
    event = events[0]
    assert event["request_id"] == response.json()["request_id"] and event["subject"] == "bob"
    assert event["question_sha256"] == question_hash(question.strip())
    assert event["outcome"] == "ok" and event["retriever"] == "hybrid"
    assert event["shown_chunk_ids"] and event["latency_ms"] >= 0
    everything = " ".join(r.getMessage() for r in caplog.records)
    assert "UNIQUE-QUESTION-TEXT" not in everything
    assert headers["Authorization"].split(" ")[1] not in everything


def test_rate_limited_requests_are_audited_too(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = make_runtime(
        stack, directory, limiter=RateLimiter(rate_per_min=60, burst=1, clock=Clock())
    )
    caplog.set_level(logging.INFO, logger="eka.audit")
    client = client_for(runtime)
    headers = bearer(runtime, "bob")
    ask(client, headers)
    ask(client, headers)
    outcomes = [json.loads(r.message)["outcome"] for r in caplog.records if r.name == "eka.audit"]
    assert outcomes == ["ok", "rate_limited"]


# ---- start-up -------------------------------------------------------------------------------


def test_start_up_without_config_or_index_serves_health_and_refuses_data(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, profile="lite", data_dir=tmp_path, directory_path=tmp_path / "none.json"
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 503
        problems = " ".join(ready.json()["problems"])
        assert "authentication" in problems and "index" in problems
        assert client.get("/v1/whoami", headers={"Authorization": "Bearer x"}).status_code == 503
        assert client.get("/dev-issuer/jwks.json").status_code == 404


def test_start_up_in_dev_issuer_mode_mounts_the_issuer_and_flags_only_the_missing_index(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        profile="lite",
        data_dir=tmp_path,
        directory_path=CORPUS / "principals.json",
        dev_issuer=True,
    )
    runtime = build_runtime(settings)
    assert runtime.verifier is not None and runtime.dev_issuer is not None
    assert [p.split(":")[0] for p in runtime.problems] == ["index"] and not runtime.ready
    with TestClient(create_app(settings)) as client:
        assert client.get("/dev-issuer/.well-known/openid-configuration").status_code == 200
        token = client.post("/dev-issuer/token", json={"user": "bob"}).json()["access_token"]
        whoami = client.get("/v1/whoami", headers={"Authorization": f"Bearer {token}"})
        assert whoami.status_code == 200 and whoami.json()["subject"] == "bob"
