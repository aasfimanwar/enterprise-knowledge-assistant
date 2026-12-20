"""S3 and S3-compatible stores, over plain HTTP with Signature Version 4. No SDK.

Only four calls are needed: GET and HEAD an object, and PUT an object and a bucket (for seeding
test data). Path-style addressing, because that is what self-hosted stores expect.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from pydantic import SecretStr

from eka.connectors.base import ConnectorError

log = logging.getLogger(__name__)

USER_AGENT = "enterprise-knowledge-assistant/0.1"
MAX_ATTEMPTS = 3
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

#: (method, url, headers, body, timeout, max_response_bytes) -> (status, response body)
Transport = Callable[[str, str, dict[str, str], bytes | None, float, int], tuple[int, bytes]]


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float, limit: int
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, resp.read(limit + 1)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(2048)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectorError(f"s3: network error: {exc}") from exc


def _sign(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def sign_request(
    *,
    method: str,
    host: str,
    path: str,
    payload_sha256: str,
    access_key: str,
    secret_key: str,
    region: str,
    now: dt.datetime,
) -> dict[str, str]:
    """The headers that authenticate one request (AWS Signature Version 4, service ``s3``)."""
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    day = now.strftime("%Y%m%d")
    headers = {"host": host, "x-amz-content-sha256": payload_sha256, "x-amz-date": amz_date}
    signed = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in sorted(headers))
    canonical_path = urllib.parse.quote(path, safe="/-._~")
    canonical = "\n".join([method, canonical_path, "", canonical_headers, signed, payload_sha256])
    scope = f"{day}/{region}/s3/aws4_request"
    to_sign = "\n".join(
        ["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()]
    )
    key = _sign(
        _sign(_sign(_sign(f"AWS4{secret_key}".encode(), day), region), "s3"), "aws4_request"
    )
    signature = hmac.new(key, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return {
        "Host": host,
        "x-amz-content-sha256": payload_sha256,
        "x-amz-date": amz_date,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
            f"SignedHeaders={signed}, Signature={signature}"
        ),
    }


class S3Client:
    def __init__(
        self,
        endpoint: str,
        bucket: str,
        access_key: str,
        secret_key: SecretStr,
        *,
        region: str = "us-east-1",
        allow_http: bool = False,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
        timeout: float = 30.0,
    ) -> None:
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConnectorError(f"s3: not a usable endpoint: {endpoint!r}")
        if parsed.scheme == "http" and not allow_http:
            raise ConnectorError("s3: refusing plain http; use https or pass the insecure flag")
        self._scheme = parsed.scheme
        self._host = parsed.netloc
        self._bucket = bucket
        self._access_key = access_key
        self._secret = secret_key
        self._region = region
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._timeout = timeout

    def _request(
        self, method: str, key: str | None, body: bytes | None = None, limit: int = 0
    ) -> tuple[int, bytes]:
        path = f"/{self._bucket}" + (f"/{key}" if key is not None else "")
        payload = hashlib.sha256(body).hexdigest() if body else EMPTY_SHA256
        for attempt in range(1, MAX_ATTEMPTS + 1):
            headers = sign_request(
                method=method,
                host=self._host,
                path=path,
                payload_sha256=payload,
                access_key=self._access_key,
                secret_key=self._secret.get_secret_value(),
                region=self._region,
                now=self._clock(),
            )
            headers["User-Agent"] = USER_AGENT
            url = f"{self._scheme}://{self._host}{urllib.parse.quote(path, safe='/-._~')}"
            status, data = self._transport(method, url, headers, body, self._timeout, limit)
            if (status == 429 or status >= 500) and attempt < MAX_ATTEMPTS:
                self._sleep(float(2**attempt))
                continue
            return status, data
        raise AssertionError("unreachable")  # pragma: no cover

    def _fail(self, what: str, status: int, data: bytes) -> ConnectorError:
        if status in {401, 403}:
            return ConnectorError(f"s3: access denied for {what}; check the access key and secret")
        return ConnectorError(f"s3: {what} failed with HTTP {status}: {data[:200]!r}")

    def get(self, key: str, max_bytes: int) -> bytes:
        status, data = self._request("GET", key, limit=max_bytes)
        if status == 404:
            raise ConnectorError(f"s3: {key} is not in bucket {self._bucket!r}")
        if status != 200:
            raise self._fail(f"reading {key}", status, data)
        if len(data) > max_bytes:
            raise ConnectorError(f"s3: {key} is larger than {max_bytes} bytes")
        return data

    def exists(self, key: str) -> bool:
        status, data = self._request("HEAD", key)
        if status == 404:
            return False
        if status != 200:
            raise self._fail(f"checking {key}", status, data)
        return True

    def put(self, key: str, data: bytes) -> None:
        status, body = self._request("PUT", key, body=data)
        if status not in {200, 201}:
            raise self._fail(f"writing {key}", status, body)

    def ensure_bucket(self) -> None:
        status, body = self._request("HEAD", None)
        if status == 200:
            return
        if status != 404:
            raise self._fail(f"checking bucket {self._bucket!r}", status, body)
        status, body = self._request("PUT", None)
        if status not in {200, 201}:
            raise self._fail(f"creating bucket {self._bucket!r}", status, body)


class S3Fs:
    """``RemoteFs`` over a bucket, optionally under a key prefix."""

    def __init__(self, client: S3Client, prefix: str = "") -> None:
        self._client = client
        self._prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        return self._client.get(self._prefix + path, max_bytes)

    def exists(self, path: str) -> bool:
        return self._client.exists(self._prefix + path)
