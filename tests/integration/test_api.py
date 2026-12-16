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


# ---- generation (step 4c) ---------------------------------------------------------------------

from eka.cache.semantic import MemoryBackend, SemanticCache  # noqa: E402
from eka.generation.grounded import GroundedAnswerer, load_prompt  # noqa: E402
from eka.llm.base import BudgetExceededError, LLMError, RateLimitedError, ReplayMissError  # noqa: E402
from eka.llm.config import ModelRole  # noqa: E402
from eka.llm.providers import FakeClient  # noqa: E402
from eka.principals import principals_for  # noqa: E402

ROLE = ModelRole(provider="fake", family="google", model="gen-1")


def with_generation(
    stack: Stack,
    directory: Any,
    handler: Any = None,
    threshold: float | None = None,
    **kwargs: Any,
) -> tuple[Runtime, FakeClient]:
    client = FakeClient(handler or (lambda r: "UK employees get 29 days of annual leave [1]."))
    answerer = GroundedAnswerer(client, ROLE, threshold=threshold)
    runtime = make_runtime(
        stack,
        directory,
        answerer=answerer,
        generation_mode="replay",
        embedder_model="hashing",
        **kwargs,
    )
    return runtime, client


def test_an_answer_comes_back_with_citations_usage_and_versions(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    runtime, client = with_generation(stack, directory)
    caplog.set_level(logging.INFO, logger="eka.audit")
    response = ask(client_for(runtime), bearer(runtime, "bob"))
    body = response.json()
    assert response.status_code == 200 and client.calls == 1
    assert body["answer"].startswith("UK employees get 29 days") and body["refused"] is False
    assert body["refusal_reason"] is None
    (citation,) = body["citations"]
    assert citation["n"] == 1 and citation["uri"] == body["retrieval"]["chunks"][0]["uri"]
    assert {"doc_id", "title", "locator", "version", "is_current"} <= set(citation)
    assert body["versions"]["prompt"] == "grounded-v1"
    assert body["versions"]["prompt_sha"] == load_prompt().sha
    assert body["versions"]["model"] == "gen-1"
    assert body["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "time_to_first_token_ms": None,  # only streamed answers have one
    }
    event = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"][-1]
    assert event["generator_called"] is True and event["refused"] is False
    assert event["prompt_sha"] == load_prompt().sha and event["cited_chunk_ids"]


def test_weak_evidence_is_refused_before_the_model_is_called(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    runtime, client = with_generation(stack, directory, threshold=2.0)
    caplog.set_level(logging.INFO, logger="eka.audit")
    body = ask(client_for(runtime), bearer(runtime, "bob")).json()
    assert body["refused"] is True and body["refusal_reason"] == "insufficient_evidence"
    assert body["answer"] == "" and body["citations"] == [] and client.calls == 0
    event = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"][-1]
    assert (
        event["outcome"] == "refused:insufficient_evidence" and event["generator_called"] is False
    )


def test_the_model_declining_is_reported_as_a_refusal(stack: Stack, directory: Any) -> None:
    runtime, _ = with_generation(stack, directory, handler=lambda r: "NOT_ENOUGH_EVIDENCE")
    body = ask(client_for(runtime), bearer(runtime, "bob")).json()
    assert body["refused"] is True and body["refusal_reason"] == "model_declined"


@pytest.mark.parametrize(
    ("error", "status", "code", "retry"),
    [
        (RateLimitedError("slow down", retry_after=7), 429, "generation_rate_limited", "7"),
        (BudgetExceededError("daily budget used"), 429, "generation_rate_limited", "60"),
        (ReplayMissError("re-record required: SECRET-DETAIL"), 503, "generation_unavailable", None),
        (LLMError("HTTP 500: SECRET-DETAIL"), 503, "generation_unavailable", None),
        (RuntimeError("boom SECRET-DETAIL"), 503, "generation_unavailable", None),
    ],
)
def test_model_failures_become_clear_errors_and_never_a_made_up_answer(
    stack: Stack, directory: Any, error: Exception, status: int, code: str, retry: str | None
) -> None:
    def fail(request: Any) -> str:
        raise error

    runtime, _ = with_generation(stack, directory, handler=fail)
    response = ask(client_for(runtime), bearer(runtime, "bob"))
    assert response.status_code == status and response.json()["error"] == code
    assert "answer" not in response.json() and "SECRET-DETAIL" not in response.text
    assert response.headers.get("Retry-After") == retry
    assert runtime.slots.acquire(blocking=False) and runtime.slots.acquire(blocking=False)
    runtime.slots.release()
    runtime.slots.release()  # the concurrency slot was given back after the failure


def test_when_generation_is_switched_on_but_unavailable_the_service_is_not_ready(
    stack: Stack, directory: Any
) -> None:
    runtime = make_runtime(
        stack,
        directory,
        answerer=None,
        generation_mode="replay",
        problems=["generation: no threshold"],
    )
    client = client_for(runtime)
    assert client.get("/readyz").status_code == 503
    assert ask(client, bearer(runtime, "bob")).json()["error"] == "not_ready"
    even_without_listed_problems = make_runtime(
        stack, directory, answerer=None, generation_mode="live"
    )
    assert not even_without_listed_problems.ready


def test_a_model_that_repeats_everything_it_was_given_still_cannot_leak_restricted_values(
    stack: Stack, directory: Any
) -> None:
    """The worst case for an answer: echo every passage. Nothing restricted may be in it."""
    import re

    def echo(request: Any) -> str:
        user = request.messages[-1].content
        return (
            " ".join(re.findall(r"<passage[^>]*>\n(.*?)\n</passage>", user, flags=re.DOTALL))
            + " [1]"
        )

    runtime, _ = with_generation(stack, directory, handler=echo)
    client = client_for(runtime)
    facts = [
        json.loads(line)
        for line in (TRUTH / "planted_facts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # The planted answer text is the needle; very short ones ("14", "3.5%") occur everywhere.
    restricted = [
        {**f, "needle": f["answer"].rstrip(".")}
        for f in facts
        if f["kind"] == "restricted" and len(f["answer"].rstrip(".")) >= 7
    ]
    assert len(restricted) >= 5
    oracle = AccessOracle(CORPUS / "manifest.jsonl", directory)
    checked = 0
    for fact in restricted:
        for user in fact["denied_users"]:
            body = ask(client, bearer(runtime, user), fact["question"], top_k=10).json()
            chunks = body["retrieval"]["chunks"]
            # A value can sit in two documents with different access lists (a phone number in the
            # HR contact sheet and in the operations emergency list). So the rule is: wherever the
            # value appears in what came back, it must be in a chunk from a document this user may
            # read, and it must not appear in the answer unless it was in such a chunk.
            holders = [c for c in chunks if fact["needle"] in c["text"]]
            assert all(oracle.allowed(c["uri"], user) for c in holders), (user, fact["id"])
            if not holders:
                assert fact["needle"] not in body["answer"], (user, fact["id"])
            checked += 1
        allowed = ask(client, bearer(runtime, fact["ask_as"]), fact["question"], top_k=10).json()
        assert allowed["refused"] is False
    assert checked >= 25


# ---- streaming (step 4c, part 2) --------------------------------------------------------------

SSE = {"Accept": "text/event-stream"}
REPLY = "UK employees get 29 days of annual leave [1]."


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.split("\n\n"):
        if block.strip():
            head, data = block.split("\n", 1)
            events.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def stream_query(client: TestClient, headers: dict[str, str], question: str = LEAVE) -> Any:
    return client.post("/v1/query", json={"question": question}, headers={**headers, **SSE})


def test_a_streamed_answer_arrives_as_meta_tokens_and_a_final_done(
    stack: Stack, directory: Any
) -> None:
    runtime, client = with_generation(stack, directory)
    http = client_for(runtime)
    headers = bearer(runtime, "bob")
    response = stream_query(http, headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    events = parse_sse(response.text)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "done" and names.count("done") == 1
    tokens = [d["text"] for n, d in events if n == "token"]
    assert len(tokens) > 3 and "".join(tokens) == REPLY
    meta = events[0][1]
    assert meta["request_id"] == response.headers["x-request-id"]
    assert meta["retrieval"]["chunks"] and meta["retrieval"]["retriever"] == "hybrid"
    done = events[-1][1]
    assert done["answer"] == REPLY and done["refused"] is False
    assert done["citations"][0]["n"] == 1 and done["versions"]["prompt"] == "grounded-v1"
    assert done["usage"]["time_to_first_token_ms"] is not None
    assert client.streams == 1 and client.calls == 0


def test_the_final_event_equals_the_non_streamed_answer(stack: Stack, directory: Any) -> None:
    runtime, _ = with_generation(stack, directory)
    http = client_for(runtime)
    headers = bearer(runtime, "bob")
    plain = ask(http, headers).json()
    done = parse_sse(stream_query(http, headers).text)[-1][1]
    for key in ("answer", "refused", "refusal_reason", "citations", "versions", "retrieval"):
        assert done[key] == plain[key], key


def test_weak_evidence_over_a_stream_is_just_meta_and_done(stack: Stack, directory: Any) -> None:
    runtime, client = with_generation(stack, directory, threshold=2.0)
    events = parse_sse(stream_query(client_for(runtime), bearer(runtime, "bob")).text)
    assert [n for n, _ in events] == ["meta", "done"]
    assert events[-1][1]["refusal_reason"] == "insufficient_evidence" and client.streams == 0


def test_a_model_refusal_over_a_stream_shows_no_refusal_text(stack: Stack, directory: Any) -> None:
    runtime, _ = with_generation(stack, directory, handler=lambda r: "NOT_ENOUGH_EVIDENCE")
    events = parse_sse(stream_query(client_for(runtime), bearer(runtime, "bob")).text)
    assert [n for n, _ in events] == ["meta", "done"]
    assert events[-1][1]["refused"] is True and events[-1][1]["refusal_reason"] == "model_declined"


def test_streams_need_the_same_credentials_and_obey_the_same_limits(
    stack: Stack, directory: Any
) -> None:
    runtime, _ = with_generation(
        stack, directory, limiter=RateLimiter(rate_per_min=60, burst=1, clock=Clock())
    )
    http = client_for(runtime)
    assert http.post("/v1/query", json={"question": "q"}, headers=SSE).status_code == 401
    headers = bearer(runtime, "bob")
    assert stream_query(http, headers).status_code == 200
    limited = stream_query(http, headers)
    assert limited.status_code == 429 and limited.json()["error"] == "rate_limited"
    assert limited.headers["content-type"].startswith("application/json")


def test_a_rate_limit_from_the_model_before_the_first_token_is_a_clean_429(
    stack: Stack, directory: Any
) -> None:
    class Busy:
        provider = "busy"

        def stream(self, request: Any) -> Any:
            raise RateLimitedError("slow down", retry_after=4)

    answerer = GroundedAnswerer(Busy(), ROLE)  # type: ignore[arg-type]
    runtime = make_runtime(stack, directory, answerer=answerer, generation_mode="live")
    response = stream_query(client_for(runtime), bearer(runtime, "bob"))
    assert response.status_code == 429 and response.headers["retry-after"] == "4"
    assert response.json()["error"] == "generation_rate_limited"
    assert runtime.slots.acquire(blocking=False) and runtime.slots.acquire(blocking=False)
    runtime.slots.release()
    runtime.slots.release()


def test_a_failure_after_some_tokens_ends_the_stream_with_an_error_event(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    class Flaky:
        provider = "flaky"

        def stream(self, request: Any) -> Any:
            def pieces() -> Any:
                yield "UK employees "
                yield "get 29 days "
                raise LLMError("connection dropped SECRET-DETAIL")

            return pieces()

    answerer = GroundedAnswerer(Flaky(), ROLE)  # type: ignore[arg-type]
    runtime = make_runtime(stack, directory, answerer=answerer, generation_mode="live")
    caplog.set_level(logging.INFO, logger="eka.audit")
    response = stream_query(client_for(runtime), bearer(runtime, "bob"))
    events = parse_sse(response.text)
    names = [n for n, _ in events]
    assert response.status_code == 200 and names[0] == "meta" and names[-1] == "error"
    assert "done" not in names and "token" in names
    assert (
        events[-1][1]["error"] == "generation_unavailable" and "SECRET-DETAIL" not in response.text
    )
    audit_events = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"]
    assert audit_events[-1]["outcome"] == "error:stream"
    assert runtime.slots.acquire(blocking=False) and runtime.slots.acquire(blocking=False)
    runtime.slots.release()
    runtime.slots.release()  # the slot came back


def test_a_streaming_request_to_a_service_without_generation_gets_json(
    runtime: Runtime,
) -> None:
    response = stream_query(client_for(runtime), bearer(runtime, "bob"))
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["retrieval"]["chunks"] and response.json().get("answer") is None


def test_streamed_answers_are_audited_with_first_token_time(
    stack: Stack, directory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    runtime, _ = with_generation(stack, directory)
    caplog.set_level(logging.INFO, logger="eka.audit")
    stream_query(client_for(runtime), bearer(runtime, "bob"))
    event = [json.loads(r.message) for r in caplog.records if r.name == "eka.audit"][-1]
    assert event["streamed"] is True and event["ttft_ms"] is not None and event["ttft_ms"] >= 0
    assert event["outcome"] == "ok" and event["prompt_sha"] == load_prompt().sha


def test_streaming_cannot_be_used_to_get_around_access_control(
    stack: Stack, directory: Any
) -> None:
    import re

    def echo(request: Any) -> str:
        user = request.messages[-1].content
        texts = re.findall(r"<passage[^>]*>\n(.*?)\n</passage>", user, flags=re.DOTALL)
        return " ".join(texts) + " [1]"

    runtime, _ = with_generation(stack, directory, handler=echo)
    http = client_for(runtime)
    for user in ("bob", "gina"):
        events = parse_sse(stream_query(http, bearer(runtime, user), SALARY).text)
        meta = events[0][1]
        assert RESTRICTED not in [c["uri"] for c in meta["retrieval"]["chunks"]], user
        # Nothing the model could echo (the passages it was given) comes from the restricted file.
        everything = json.dumps(events)
        assert "executive-compensation-bands" not in everything, user
    alice = parse_sse(stream_query(http, bearer(runtime, "alice"), SALARY).text)
    assert RESTRICTED in [c["uri"] for c in alice[0][1]["retrieval"]["chunks"]]


# ---- semantic cache (ADR-025) ---------------------------------------------------------------


def cached_runtime(stack: Stack, directory: Any) -> tuple[Runtime, FakeClient, MemoryBackend]:
    client = FakeClient(lambda r: "Twenty nine days [1, 2].")
    backend = MemoryBackend()
    runtime = make_runtime(
        stack,
        directory,
        answerer=GroundedAnswerer(client, ROLE),
        generation_mode="live",
        cache=SemanticCache(backend, stack.embedder, threshold=0.99),
        state=stack.state,
    )
    return runtime, client, backend


def test_a_repeated_question_is_answered_without_retrieval_or_a_model_call(
    stack: Stack, directory: Any
) -> None:
    runtime, model, _backend = cached_runtime(stack, directory)
    api = client_for(runtime)
    first = ask(api, bearer(runtime, "bob")).json()
    runtime.retriever = object()  # a hit must not touch it
    again = ask(api, bearer(runtime, "bob"))
    assert again.status_code == 200
    second = again.json()
    assert (first["cache"], second["cache"]) == ("miss", "exact")
    assert second["answer"] == first["answer"]
    assert second["citations"] == first["citations"]
    assert [c["n"] for c in first["citations"]] == [1, 2]
    assert second["request_id"] != first["request_id"]
    assert model.calls == 1


def test_people_with_different_access_never_share_an_entry(stack: Stack, directory: Any) -> None:
    runtime, model, _backend = cached_runtime(stack, directory)
    api = client_for(runtime)
    users = sorted(directory.users)
    for user in users:
        ask(api, bearer(runtime, user))
    distinct = {principals_for(directory.get(u)) for u in users}
    assert model.calls == len(distinct) > 1


def test_a_change_to_the_index_starts_a_new_scope(stack: Stack, directory: Any) -> None:
    runtime, model, _backend = cached_runtime(stack, directory)
    api = client_for(runtime)
    ask(api, bearer(runtime, "bob"))
    doc_id = sorted(stack.state.active_doc_ids())[0]
    with stack.state.transaction() as conn:
        conn.execute("UPDATE documents SET meta_hash = 'changed' WHERE doc_id = ?", (doc_id,))
    assert ask(api, bearer(runtime, "bob")).json()["cache"] == "miss"
    assert model.calls == 2


def test_a_cached_answer_citing_an_unreadable_chunk_is_not_served(
    stack: Stack, directory: Any
) -> None:
    """Defence in depth: even a wrongly filed entry goes through the access check again."""
    runtime, model, backend = cached_runtime(stack, directory)
    api = client_for(runtime)
    ask(api, bearer(runtime, "bob"))
    ((scope, rows),) = backend._data.items()
    ((key, raw),) = rows.items()
    row = json.loads(raw)
    row["response"]["retrieval"]["chunks"][0]["chunk_id"] = "0" * 32
    backend.put(scope, key, json.dumps(row), 60)
    assert ask(api, bearer(runtime, "bob")).json()["cache"] == "miss"
    assert model.calls == 2


def test_a_cache_hit_streams_as_meta_then_done(stack: Stack, directory: Any) -> None:
    runtime, _model, _backend = cached_runtime(stack, directory)
    api = client_for(runtime)
    ask(api, bearer(runtime, "bob"))
    headers = {**bearer(runtime, "bob"), "Accept": "text/event-stream"}
    response = ask(api, headers)
    assert response.text.startswith("event: meta")
    assert "event: done" in response.text
    assert '"cache": "exact"' in response.text
