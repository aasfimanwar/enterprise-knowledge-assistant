"""The S3 client: request signing checked against botocore, and the failure rules."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from botocore.auth import S3SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from pydantic import SecretStr

from eka.connectors.base import ConnectorError
from eka.connectors.s3 import S3Client, S3Fs, sign_request

NOW = dt.datetime(2026, 12, 17, 9, 30, 15, tzinfo=dt.UTC)
KEY, SECRET = "AKIAEXAMPLEKEY", "example/secret+key"


class _Frozen(dt.datetime):
    @classmethod
    def now(cls, tz: Any = None) -> _Frozen:
        return cls(2026, 12, 17, 9, 30, 15, tzinfo=tz or dt.UTC)

    @classmethod
    def utcnow(cls) -> _Frozen:
        return cls(2026, 12, 17, 9, 30, 15)


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", "/bucket/hr/handbook-2025.docx", "UNSIGNED"),
        ("HEAD", "/bucket/finance/q3 report (final).xlsx", "UNSIGNED"),
        ("GET", "/bucket/manifest.jsonl", "UNSIGNED"),
    ],
)
def test_signatures_match_botocore(
    method: str, path: str, payload: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import botocore.auth

    monkeypatch.setattr(botocore.auth.datetime, "datetime", _Frozen)
    import hashlib
    import urllib.parse

    empty = hashlib.sha256(b"").hexdigest()
    request = AWSRequest(
        method=method,
        url=f"http://store.example:8333{urllib.parse.quote(path, safe='/-._~')}",
        headers={"x-amz-content-sha256": empty},
    )
    S3SigV4Auth(Credentials(KEY, SECRET), "s3", "us-east-1").add_auth(request)
    ours = sign_request(
        method=method,
        host="store.example:8333",
        path=path,
        payload_sha256=empty,
        access_key=KEY,
        secret_key=SECRET,
        region="us-east-1",
        now=NOW,
    )
    assert ours["Authorization"] == request.headers["Authorization"]


class FakeStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.statuses: list[int] = []

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, bytes]:
        self.calls.append((method, url))
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=" + KEY)
        assert SECRET not in str(headers)
        if self.statuses:
            return self.statuses.pop(0), b""
        key = url.split("/", 3)[3]
        if method == "PUT":
            self.objects[key] = body or b""
            return 200, b""
        if key not in self.objects:
            return 404, b""
        return 200, b"" if method == "HEAD" else self.objects[key][: n + 1]


def client(store: FakeStore, **kw: Any) -> S3Client:
    return S3Client(
        "https://store.example",
        "bucket",
        KEY,
        SecretStr(SECRET),
        transport=store,
        sleep=lambda _s: None,
        clock=lambda: NOW,
        **kw,
    )


def test_objects_round_trip_through_the_fs_view() -> None:
    store = FakeStore()
    c = client(store)
    c.put("corpus/a b.txt", b"hello")
    fs = S3Fs(c, prefix="corpus")
    assert fs.read_bytes("a b.txt", 100) == b"hello"
    assert fs.exists("a b.txt") and not fs.exists("missing.txt")
    assert "corpus/a%20b.txt" in store.calls[0][1]


def test_missing_oversized_and_denied_objects_are_connector_errors() -> None:
    store = FakeStore()
    c = client(store)
    with pytest.raises(ConnectorError, match="not in bucket"):
        c.get("nope", 10)
    c.put("big", b"x" * 50)
    with pytest.raises(ConnectorError, match="larger than"):
        c.get("big", 10)
    store.statuses = [403]
    with pytest.raises(ConnectorError, match="access denied"):
        c.get("big", 100)


def test_throttling_is_retried_a_bounded_number_of_times() -> None:
    store = FakeStore()
    c = client(store)
    store.objects["bucket/k"] = b"v"
    store.statuses = [503, 429]
    assert c.get("k", 10) == b"v"
    store.statuses = [503, 503, 503]
    before = len(store.calls)
    with pytest.raises(ConnectorError, match="HTTP 503"):
        c.get("k", 10)
    assert len(store.calls) - before == 3


def test_plain_http_needs_an_explicit_flag_and_bad_endpoints_are_refused() -> None:
    with pytest.raises(ConnectorError, match="plain http"):
        S3Client("http://store:8333", "b", KEY, SecretStr(SECRET))
    S3Client("http://store:8333", "b", KEY, SecretStr(SECRET), allow_http=True)
    with pytest.raises(ConnectorError, match="usable endpoint"):
        S3Client("store:8333", "b", KEY, SecretStr(SECRET))


def test_bucket_is_created_only_when_missing() -> None:
    store = FakeStore()
    c = client(store)
    store.statuses = [404, 200]
    c.ensure_bucket()
    assert [m for m, _ in store.calls] == ["HEAD", "PUT"]
