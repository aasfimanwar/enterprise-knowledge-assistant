"""Headers and the surface the API exposes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eka.api.main import SECURITY_HEADERS, create_app
from eka.config import Settings
from tests.helpers import Stack
from tests.integration.test_api import CORPUS, bearer, client_for, make_runtime


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    s = Stack(CORPUS, source="synthetic")
    s.run()
    yield s
    s.close()


@pytest.fixture(scope="module")
def directory() -> Any:
    from eka.principals import load_directory

    return load_directory(CORPUS / "principals.json")


def test_every_response_carries_the_security_headers(stack: Stack, directory: Any) -> None:
    runtime = make_runtime(stack, directory)
    api = client_for(runtime)
    paths = [
        api.get("/healthz"),
        api.get("/readyz"),
        api.get("/metrics"),
        api.post("/v1/query", json={"question": "x"}),
        api.post("/v1/query", json={"question": ""}, headers=bearer(runtime, "bob")),
        api.get("/nothing-here"),
    ]
    for response in paths:
        for name, value in SECURITY_HEADERS.items():
            assert response.headers.get(name) == value, (response.url, name)
        assert response.headers["X-Request-ID"]
    assert "default-src 'none'" in SECURITY_HEADERS["Content-Security-Policy"]


def test_the_interactive_docs_and_schema_are_off_unless_asked_for(
    stack: Stack, directory: Any
) -> None:
    runtime = make_runtime(stack, directory)
    api = client_for(runtime)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert api.get(path).status_code == 404, path
    on = TestClient(create_app(Settings(_env_file=None, profile="lite", api_docs=True), runtime))
    assert on.get("/openapi.json").status_code == 200
