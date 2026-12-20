"""A small stand-in for Microsoft Graph, built from a corpus folder and its manifest.

It answers the few calls the SharePoint connector makes, in the shapes Graph documents, and it
adds the awkward entries a real tenant has: sharing links, a guest nobody mapped, and a group that
only has limited access. The connector must grant nothing for those. Used by the tests (in
process) and by ``docker compose --profile connector-sharepoint`` (over http).
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import uuid
from collections.abc import Callable
from datetime import UTC
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from eka.connectors.manifest import MANIFEST_NAME, parse_manifest
from eka.documents import SourceItem

TENANT = "mock-tenant"
DRIVE = "eka-drive"
CLIENT_ID = "mock-client"
CLIENT_SECRET = "mock-client-secret"  # noqa: S105  the test server accepts only this
ACCESS_TOKEN = "mock-access-token"  # noqa: S105
EVERYONE_LOGIN = f"spo-grid-all-users/{TENANT}"
_MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "html": "text/html",
    "md": "text/markdown",
    "txt": "text/plain",
}

Response = tuple[int, dict[str, str], bytes]


def mock_id(principal: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"eka-mock:{principal}"))


def _digest(kind: str, path: str) -> str:
    return f"{kind}-{hashlib.sha1(path.encode(), usedforsecurity=False).hexdigest()[:12]}"


def principal_map_for(items: list[SourceItem]) -> dict[str, str]:
    """What an administrator would write for this tenant: identity key -> principal."""
    mapping = {EVERYONE_LOGIN: "*"}
    for principal in sorted({p for i in items for p in i.acl if p != "*"}):
        mapping[mock_id(principal)] = principal
    return mapping


def principal_map_yaml(items: list[SourceItem]) -> str:
    lines = [
        "# Who in SharePoint is who in the assistant. Written by `eka connectors graph-mock",
        "# --print-principal-map` for the test server; for a real tenant list your Entra group",
        "# object ids (or site group login names) here instead.",
        "principals:",
    ]
    lines += [f'  "{key}": "{value}"' for key, value in principal_map_for(items).items()]
    return "\n".join(lines) + "\n"


class MockGraph:
    def __init__(self, corpus: Path, page_size: int = 25) -> None:
        self.page_size = page_size
        self.root = corpus
        manifest = (corpus / MANIFEST_NAME).read_text(encoding="utf-8")
        self.items = parse_manifest(manifest, "mock")
        self.by_id: dict[str, SourceItem] = {_digest("file", i.uri): i for i in self.items}
        self.folders: dict[str, str] = {}  # folder id -> path
        for item in self.items:
            parts = item.uri.split("/")[:-1]
            for n in range(1, len(parts) + 1):
                path = "/".join(parts[:n])
                self.folders[_digest("folder", path)] = path
        #: Statuses to answer the next requests with, before behaving normally.
        self.faults: list[int] = []
        self.requests: list[str] = []

    # ---- JSON shapes --------------------------------------------------------------------

    def _file(self, base: str, file_id: str, item: SourceItem) -> dict[str, Any]:
        path = self.root / item.uri
        fields: dict[str, Any] = {
            "Title": item.title,
            "Department": item.department.title(),
            "Sensitivity": item.sensitivity.title(),
            "ContentType": "Document",
            "_UIVersionString": "1.0",
        }
        for key, value in (
            ("SeriesId", item.series_id),
            ("DocVersion", item.version),
            ("EffectiveDate", item.effective_date and f"{item.effective_date}T00:00:00Z"),
            ("ValidUntil", item.valid_until and f"{item.valid_until}T00:00:00Z"),
            ("Region", item.region),
        ):
            if value:
                fields[key] = value
        parent = "/".join(item.uri.split("/")[:-1])
        return {
            "id": file_id,
            "name": item.uri.split("/")[-1],
            "size": path.stat().st_size if path.exists() else 0,
            "lastModifiedDateTime": item.last_modified.astimezone(UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "file": {"mimeType": _MIME.get(item.doc_type, "application/octet-stream")},
            "parentReference": {"driveId": DRIVE, "path": f"/drives/{DRIVE}/root:/{parent}"},
            "listItem": {"fields": fields},
            "@microsoft.graph.downloadUrl": f"{base}/download/{file_id}?tempauth=mock",
        }

    def _folder(self, folder_id: str, path: str) -> dict[str, Any]:
        return {
            "id": folder_id,
            "name": path.split("/")[-1],
            "lastModifiedDateTime": "2025-01-01T00:00:00Z",
            "folder": {"childCount": 1},
        }

    def _permissions(self, item: SourceItem) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        inherited = {"path": f"/drive/root:/{item.uri.split('/')[0]}"}
        for n, principal in enumerate(item.acl, start=1):
            if principal == "*":
                granted: dict[str, Any] = {
                    "siteGroup": {
                        "id": "3",
                        "displayName": "Everyone except external users",
                        "loginName": EVERYONE_LOGIN,
                    }
                }
            elif principal.startswith("group:"):
                name = principal.split(":", 1)[1]
                granted = {"group": {"id": mock_id(principal), "displayName": name}}
            else:
                name = principal.split(":", 1)[1]
                granted = {
                    "user": {
                        "id": mock_id(principal),
                        "displayName": name,
                        "email": f"{name}@example.test",
                    },
                    "siteUser": {"id": "7", "displayName": name, "loginName": f"i:0#.f|{name}"},
                }
            out.append(
                {
                    "id": f"perm-{n}",
                    "roles": ["read"],
                    "grantedToV2": granted,
                    "inheritedFrom": inherited,
                }
            )
        # Things a real tenant also returns, none of which may grant access:
        out.append(
            {
                "id": "link-org",
                "roles": ["read"],
                "link": {"scope": "organization", "type": "view", "webUrl": "https://mock/s/x"},
            }
        )
        out.append(
            {
                "id": "guest",
                "roles": ["read"],
                "grantedToV2": {"user": {"id": "guest-0001", "displayName": "External Guest"}},
            }
        )
        if "group:all-staff" not in item.acl:
            out.append(
                {
                    "id": "limited",
                    "roles": ["sp.limited access"],
                    "grantedToV2": {
                        "group": {"id": mock_id("group:all-staff"), "displayName": "all-staff"}
                    },
                }
            )
        return out

    # ---- the HTTP surface ---------------------------------------------------------------

    def _page(self, url: urllib.parse.SplitResult, rows: list[dict[str, Any]]) -> dict[str, Any]:
        query = urllib.parse.parse_qs(url.query)
        top = min(int(query.get("$top", [self.page_size])[0]), self.page_size)
        start = int(query.get("$skiptoken", ["0"])[0])
        page: dict[str, Any] = {"value": rows[start : start + top]}
        if start + top < len(rows):
            query["$skiptoken"] = [str(start + top)]
            flat = urllib.parse.urlencode({k: v[0] for k, v in query.items()}, safe="$(),=")
            page["@odata.nextLink"] = f"{url.scheme}://{url.netloc}{url.path}?{flat}"
        return page

    def _json(
        self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None
    ) -> Response:
        return (
            status,
            {"Content-Type": "application/json", **(headers or {})},
            json.dumps(body).encode(),
        )

    def handle(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float = 0,
        limit: int = 0,
    ) -> Response:
        parts = urllib.parse.urlsplit(url)
        path = parts.path
        base = f"{parts.scheme}://{parts.netloc}"
        self.requests.append(f"{method} {path}")
        if self.faults:
            status = self.faults.pop(0)
            return self._json(status, {"error": {"code": "throttled"}}, {"Retry-After": "0"})
        if method == "POST" and path == f"/{TENANT}/oauth2/v2.0/token":
            form = urllib.parse.parse_qs((body or b"").decode())
            if form.get("client_secret") != [CLIENT_SECRET] or form.get("client_id") != [CLIENT_ID]:
                return self._json(401, {"error": "invalid_client"})
            return self._json(200, {"access_token": ACCESS_TOKEN, "expires_in": 3600})
        if method == "GET" and path.startswith("/download/"):
            file_id = path.rsplit("/", 1)[1]
            item = self.by_id.get(file_id)
            if item is None or not (self.root / item.uri).exists():
                return self._json(404, {})
            return (
                200,
                {"Content-Type": "application/octet-stream"},
                (self.root / item.uri).read_bytes(),
            )
        if not path.startswith(f"/v1.0/drives/{DRIVE}/"):
            return self._json(404, {"error": {"code": "itemNotFound"}})
        if headers.get("Authorization") != f"Bearer {ACCESS_TOKEN}":
            return self._json(401, {"error": {"code": "InvalidAuthenticationToken"}})
        rest = path.removeprefix(f"/v1.0/drives/{DRIVE}/")
        if rest == "root/children":
            return self._json(200, self._page(parts, self._list_children(base, "")))
        segments = rest.split("/")
        if segments[0] != "items" or len(segments) not in {2, 3}:
            return self._json(404, {"error": {"code": "itemNotFound"}})
        item_id = segments[1]
        tail = segments[2] if len(segments) == 3 else ""
        if item_id in self.folders and tail == "children":
            return self._json(
                200, self._page(parts, self._list_children(base, self.folders[item_id]))
            )
        file_item = self.by_id.get(item_id)
        if file_item is None:
            return self._json(404, {"error": {"code": "itemNotFound"}})
        if tail == "":
            return self._json(200, self._file(base, item_id, file_item))
        if tail == "permissions":
            return self._json(200, self._page(parts, self._permissions(file_item)))
        return self._json(404, {"error": {"code": "itemNotFound"}})

    def _list_children(self, base: str, folder: str) -> list[dict[str, Any]]:
        depth = folder.count("/") + 1 if folder else 0
        rows: list[dict[str, Any]] = []
        for folder_id, path in sorted(self.folders.items(), key=lambda kv: kv[1]):
            parent = path.rsplit("/", 1)[0] if "/" in path else ""
            if parent == folder and path.count("/") == depth:
                rows.append(self._folder(folder_id, path))
        for file_id, item in sorted(self.by_id.items(), key=lambda kv: kv[1].uri):
            parent = item.uri.rsplit("/", 1)[0] if "/" in item.uri else ""
            if parent == folder:
                rows.append(self._file(base, file_id, item))
        return rows


def serve(mock: MockGraph, host: str, port: int) -> None:
    handler: Callable[..., Any]

    class Handler(BaseHTTPRequestHandler):
        def _run(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            host_header = self.headers.get("Host", f"{host}:{port}")
            url = f"http://{host_header}{self.path}"
            status, headers, data = mock.handle(
                self.command, url, {k: v for k, v in self.headers.items()}, body
            )
            self.send_response(status)
            for key, value in {**headers, "Content-Length": str(len(data))}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        do_GET = _run  # noqa: N815
        do_POST = _run  # noqa: N815

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    handler = Handler
    ThreadingHTTPServer((host, port), handler).serve_forever()
