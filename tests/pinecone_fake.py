"""An in-memory stand-in for the Pinecone REST API (the calls the adapter makes, ADR-023).

It evaluates the metadata filter the way Pinecone documents it for list fields: ``$in`` matches
when any element of the field is in the given values. That lets the access tests run the real
request bodies, not a mock that ignores them.
"""

from __future__ import annotations

import json
import math
from typing import Any

HOST = "eka-fake.svc.example.pinecone.io"


def _matches(metadata: dict[str, Any], flt: dict[str, Any]) -> bool:
    if "$and" in flt:
        return all(_matches(metadata, part) for part in flt["$and"])
    ((name, condition),) = flt.items()
    value = metadata.get(name)
    values = value if isinstance(value, list) else [value]
    ((op, wanted),) = condition.items()
    if op == "$in":
        return any(v in wanted for v in values)
    if op == "$eq":
        return any(v == wanted for v in values)
    raise AssertionError(f"the adapter must not send {op}")


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


class FakePinecone:
    def __init__(self, dim: int = 256, metric: str = "cosine") -> None:
        self.dim = dim
        self.metric = metric
        self.ready = True
        self.namespaces: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}
        #: (method, path, headers, body) of every call, in order.
        self.calls: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
        #: Statuses to answer with before behaving normally.
        self.fail_with: list[int] = []

    def bodies(self, path: str) -> list[dict[str, Any]]:
        return [body for _m, p, _h, body in self.calls if p == path]

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        path = "/" + url.removeprefix("https://").split("/", 1)[1]
        data: dict[str, Any] = json.loads(body) if body else {}
        self.calls.append((method, path, headers, data))
        if self.fail_with:
            return self.fail_with.pop(0), {"Retry-After": "1"}, b"injected failure"
        status, reply = self._handle(method, path, data)
        return status, {}, json.dumps(reply).encode()

    def _handle(self, method: str, path: str, data: dict[str, Any]) -> tuple[int, Any]:
        if method == "GET" and path.startswith("/indexes/"):
            return 200, {
                "name": path.rsplit("/", 1)[1],
                "dimension": self.dim,
                "metric": self.metric,
                "host": HOST,
                "status": {"ready": self.ready},
            }
        namespace = data.get("namespace", "")
        if path == "/vectors/upsert":
            space = self.namespaces.setdefault(namespace, {})
            for v in data["vectors"]:
                space[v["id"]] = (v["values"], v["metadata"])
            return 200, {"upsertedCount": len(data["vectors"])}
        if path == "/describe_index_stats":
            counts = {n: {"vectorCount": len(s)} for n, s in self.namespaces.items()}
            return 200, {"namespaces": counts, "dimension": self.dim}
        if namespace not in self.namespaces:
            if path == "/query":
                return 200, {"matches": []}
            return 404, {"code": 5, "message": "Namespace not found"}
        space = self.namespaces[namespace]
        if path == "/vectors/delete":
            if data.get("deleteAll"):
                space.clear()
            for i in data.get("ids", []):
                space.pop(i, None)
            return 200, {}
        if path == "/vectors/update":
            space[data["id"]][1].update(data["setMetadata"])
            return 200, {}
        if path == "/query":
            matches: list[dict[str, Any]] = [
                {"id": i, "score": _cosine(data["vector"], values), "metadata": dict(meta)}
                for i, (values, meta) in space.items()
                if _matches(meta, data["filter"])
            ]
            matches.sort(key=lambda m: -m["score"])
            return 200, {"matches": matches[: data["topK"]]}
        return 404, {"message": f"unknown path {path}"}
