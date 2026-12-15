"""Pinecone over its REST API (ADR-023). No SDK; the HTTP layer is injectable for tests.

Pinecone holds vectors and the four fields needed to filter: access principals, currency,
department and document id. Text, titles and paths stay in SQLite. Every failure raises
``VectorStoreError`` so that callers return nothing rather than something partial or unfiltered.

The adapter never creates an index. ``ensure_index`` checks the one made in the console.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from eka.llm.base import BudgetExceededError
from eka.llm.budget import RequestBudget
from eka.vectorstore.base import (
    EmbedderMismatchError,
    Hit,
    IndexSpec,
    QueryFilter,
    VectorRecord,
    VectorStoreError,
)

#: (method, url, headers, body, timeout) -> (status, response headers, response body)
Transport = Callable[
    [str, str, dict[str, str], bytes | None, float], tuple[int, dict[str, str], bytes]
]

API_VERSION = "2026-04"
CONTROL_URL = "https://api.pinecone.io"
USER_AGENT = "enterprise-knowledge-assistant/0.1"
FILTER_FIELDS = ("acl_principals", "is_current", "department", "doc_id")
UPSERT_BATCH = 100  # keeps a request of 768-dimension vectors under the 2 MB limit
DELETE_BATCH = 1000
MAX_ATTEMPTS = 3


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
) -> tuple[int, dict[str, str], bytes]:
    if not url.startswith("https://"):
        raise VectorStoreError("only https endpoints are allowed")
    req = urllib.request.Request(url, data=body, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise VectorStoreError(f"pinecone: network error: {exc}") from exc


def _batches[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class PineconeStore:
    def __init__(
        self,
        api_key: SecretStr,
        *,
        index_name: str,
        namespace: str,
        api_version: str = API_VERSION,
        control_url: str = CONTROL_URL,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 30.0,
        budget: RequestBudget | None = None,
        meta_path: Path | None = None,
    ) -> None:
        self._key = api_key
        self._index_name = index_name
        self._namespace = namespace
        self._api_version = api_version
        self._control_url = control_url.rstrip("/")
        self._transport = transport
        self._sleep = sleep
        self._timeout = timeout
        self._budget = budget
        self._meta_path = meta_path
        self._host: str | None = None

    # ---- HTTP -----------------------------------------------------------------------

    def _call(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        missing_ok: bool = False,
    ) -> dict[str, Any]:
        headers = {
            "Api-Key": self._key.get_secret_value(),
            "X-Pinecone-Api-Version": self._api_version,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self._budget is not None:
                try:
                    self._budget.reserve("pinecone")
                except BudgetExceededError as exc:
                    raise VectorStoreError(
                        "pinecone: daily request limit reached (config/pinecone.yaml)"
                    ) from exc
            status, resp_headers, data = self._transport(method, url, headers, body, self._timeout)
            if (status == 429 or status >= 500) and attempt < MAX_ATTEMPTS:
                lowered = {k.lower(): v for k, v in resp_headers.items()}
                try:
                    wait = float(lowered.get("retry-after", ""))
                except ValueError:
                    wait = 2.0**attempt
                self._sleep(min(wait, 30.0))
                continue
            break
        # Pinecone answers 404 when deleting from a namespace that was never written.
        if missing_ok and status == 404:
            return {}
        if status != 200:
            raise VectorStoreError(
                f"pinecone: HTTP {status}: {data[:200].decode('utf-8', 'replace')}"
            )
        try:
            parsed = json.loads(data or b"{}")
        except json.JSONDecodeError as exc:
            raise VectorStoreError("pinecone: unreadable response") from exc
        if not isinstance(parsed, dict):
            raise VectorStoreError("pinecone: unexpected response shape")
        return parsed

    def _data(self, path: str, payload: dict[str, Any], missing_ok: bool = False) -> dict[str, Any]:
        if self._host is None:
            raise VectorStoreError("pinecone: call ensure_index before using the store")
        return self._call("POST", f"https://{self._host}{path}", payload, missing_ok)

    # ---- index ----------------------------------------------------------------------

    def ensure_index(self, spec: IndexSpec) -> None:
        info = self._call("GET", f"{self._control_url}/indexes/{self._index_name}")
        if info.get("dimension") != spec.dim or info.get("metric") != spec.metric:
            raise EmbedderMismatchError(
                f"pinecone index {self._index_name!r} is dimension {info.get('dimension')}, "
                f"metric {info.get('metric')}; {spec.embedder_model!r} needs {spec.dim}, "
                f"{spec.metric}"
            )
        if not (info.get("status") or {}).get("ready"):
            raise VectorStoreError(f"pinecone index {self._index_name!r} is not ready")
        host = str(info.get("host", ""))
        # The key is sent to this host, so it has to be one of Pinecone's.
        if not host.endswith(".pinecone.io") or "/" in host or "@" in host:
            raise VectorStoreError("pinecone: the index host is not a pinecone.io name")
        self._check_embedder(spec)
        self._host = host

    def _check_embedder(self, spec: IndexSpec) -> None:
        """Pinecone records the dimension but not the model, so the model name is kept locally."""
        if self._meta_path is None:
            return
        key = f"{self._index_name}/{self._namespace}"
        known: dict[str, dict[str, Any]] = {}
        if self._meta_path.exists():
            known = json.loads(self._meta_path.read_text(encoding="utf-8"))
        if key in known:
            spec.check_compatible(IndexSpec(**known[key]))
            return
        known[key] = {
            "embedder_model": spec.embedder_model,
            "embedder_runtime": spec.embedder_runtime,
            "dim": spec.dim,
            "metric": spec.metric,
        }
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_path.write_text(json.dumps(known, indent=2), encoding="utf-8")

    # ---- writes ---------------------------------------------------------------------

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for batch in _batches(records, UPSERT_BATCH):
            vectors = [
                {
                    "id": r.id,
                    "values": r.vector,
                    "metadata": {
                        k: r.payload[k] for k in FILTER_FIELDS if r.payload.get(k) is not None
                    },
                }
                for r in batch
            ]
            self._data("/vectors/upsert", {"vectors": vectors, "namespace": self._namespace})

    def delete(self, ids: Sequence[str]) -> None:
        for batch in _batches(ids, DELETE_BATCH):
            self._data(
                "/vectors/delete",
                {"ids": list(batch), "namespace": self._namespace},
                missing_ok=True,
            )

    def clear(self) -> None:
        """Remove every vector in this namespace."""
        self._data(
            "/vectors/delete", {"deleteAll": True, "namespace": self._namespace}, missing_ok=True
        )

    def set_current(self, ids: Sequence[str], is_current: bool, superseded_by: str | None) -> None:
        # superseded_by is not a filter field; SQLite keeps it.
        for chunk_id in ids:
            self._data(
                "/vectors/update",
                {
                    "id": chunk_id,
                    "setMetadata": {"is_current": is_current},
                    "namespace": self._namespace,
                },
            )

    # ---- reads ----------------------------------------------------------------------

    @staticmethod
    def _filter(flt: QueryFilter) -> dict[str, Any]:
        """Positive operators only: ``$in`` on a list field matches if any element matches."""
        clauses: list[dict[str, Any]] = [{"acl_principals": {"$in": sorted(flt.principals)}}]
        if flt.current_only:
            clauses.append({"is_current": {"$eq": True}})
        if flt.departments:
            clauses.append({"department": {"$in": list(flt.departments)}})
        return {"$and": clauses}

    def query(self, vector: Sequence[float], top_k: int, flt: QueryFilter) -> list[Hit]:
        if not flt.principals or top_k <= 0:
            return []
        reply = self._data(
            "/query",
            {
                "namespace": self._namespace,
                "vector": list(vector),
                "topK": top_k,
                "filter": self._filter(flt),
                "includeMetadata": True,
                "includeValues": False,
            },
        )
        try:
            return [
                Hit(id=m["id"], score=m["score"], payload=m.get("metadata") or {})
                for m in reply["matches"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise VectorStoreError("pinecone: unexpected query response shape") from exc

    def count(self) -> int:
        """Vectors in this namespace. Pinecone notes that this figure can lag behind writes."""
        namespaces = self._data("/describe_index_stats", {}).get("namespaces") or {}
        return int((namespaces.get(self._namespace) or {}).get("vectorCount", 0))

    def close(self) -> None:
        """Nothing to close: each call is its own request."""
