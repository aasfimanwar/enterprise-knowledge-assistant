"""SharePoint (a document library) through Microsoft Graph, using app-only sign-in.

Who may read a file is taken from its Graph permissions, and only from explicit grants to a user
or group that the principal map names. Sharing links, "anyone" grants, unmapped people and unknown
role names grant nothing. A file with no mapped reader is not indexed.

Verified against the shapes in Microsoft's Graph v1.0 reference for driveItem and its permissions
(https://learn.microsoft.com/graph/api/driveitem-list-permissions). Not yet run against a live
tenant; see ADR-026.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from eka.connectors.base import ConnectorError
from eka.connectors.manifest import safe_relative_path
from eka.documents import SourceItem

log = logging.getLogger(__name__)

USER_AGENT = "enterprise-knowledge-assistant/0.1"
MAX_ATTEMPTS = 3
MAX_JSON_BYTES = 10 * 1024 * 1024
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_DEPTH = 20
MAX_ITEMS = 100_000
#: Graph role names that mean "may read the content". Anything else is ignored.
READ_ROLES = frozenset({"read", "write", "owner"})
SCOPE = "https://graph.microsoft.com/.default"

#: (method, url, headers, body, timeout, response limit) -> (status, response headers, body)
Transport = Callable[
    [str, str, dict[str, str], bytes | None, float, int], tuple[int, dict[str, str], bytes]
]


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float, limit: int
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, dict(resp.headers.items()), resp.read(limit + 1)
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read(2048)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectorError(f"graph: network error: {exc}") from exc


# ---- the parts of Graph's responses this connector relies on -----------------------------


class Identity(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    displayName: str | None = None  # noqa: N815
    loginName: str | None = None  # noqa: N815
    email: str | None = None
    userPrincipalName: str | None = None  # noqa: N815


class GrantedToV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user: Identity | None = None
    group: Identity | None = None
    siteUser: Identity | None = None  # noqa: N815
    siteGroup: Identity | None = None  # noqa: N815


class Permission(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    roles: list[str] = []
    grantedToV2: GrantedToV2 | None = None  # noqa: N815
    link: dict[str, Any] | None = None


class PermissionPage(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    value: list[Permission]
    next_link: str | None = Field(default=None, alias="@odata.nextLink")


class ListItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fields: dict[str, Any] = {}


class DriveItem(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    name: str
    lastModifiedDateTime: datetime  # noqa: N815
    size: int | None = None
    file: dict[str, Any] | None = None
    folder: dict[str, Any] | None = None
    deleted: dict[str, Any] | None = None
    listItem: ListItem | None = None  # noqa: N815
    download_url: str | None = Field(default=None, alias="@microsoft.graph.downloadUrl")


class ItemPage(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    value: list[DriveItem]
    next_link: str | None = Field(default=None, alias="@odata.nextLink")


class TokenResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    access_token: str
    expires_in: int = 3600


# ---- who is who ------------------------------------------------------------------------


class PrincipalMap:
    """SharePoint identities to this assistant's principals (``group:hr``, ``user:alice``, ``*``).

    A key can be an Entra object id, a login name, an email or a display name, compared without
    regard to case. Numeric ids that SharePoint assigns to its own site users and groups are never
    used as keys, because they are only unique within one site.
    """

    def __init__(self, mapping: dict[str, str]) -> None:
        self._map = {key.strip().lower(): value for key, value in mapping.items()}

    @classmethod
    def load(cls, path: Path) -> PrincipalMap:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            mapping = raw["principals"]
            if not isinstance(mapping, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
            ):
                raise ValueError("principals must map text to text")
        except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
            raise ConnectorError(f"graph: cannot read the principal map {path}: {exc}") from exc
        return cls(mapping)

    def resolve(self, granted: GrantedToV2) -> str | None:
        for facet in (granted.user, granted.group, granted.siteUser, granted.siteGroup):
            if facet is None:
                continue
            numeric_local_id = facet is granted.siteUser or facet is granted.siteGroup
            keys = [
                None if numeric_local_id else facet.id,
                facet.loginName,
                facet.email,
                facet.userPrincipalName,
                facet.displayName,
            ]
            for key in keys:
                if key and (found := self._map.get(key.strip().lower())):
                    return found
        return None


class FieldNames(BaseModel):
    """The names of the document library's columns that hold our metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    department: str = "Department"
    sensitivity: str = "Sensitivity"
    title: str = "Title"
    series_id: str = "SeriesId"
    version: str = "DocVersion"
    effective_date: str = "EffectiveDate"
    valid_until: str = "ValidUntil"
    region: str = "Region"


class GraphSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str = "https://graph.microsoft.com/v1.0"
    token_url: str | None = None  # default: the Entra authority for tenant_id
    tenant_id: str
    client_id: str
    drive_id: str
    page_size: int = 100
    #: True only for the local test server, which speaks plain http.
    mock: bool = False
    fields: FieldNames = FieldNames()


# ---- the client -------------------------------------------------------------------------


class GraphClient:
    def __init__(
        self,
        settings: GraphSettings,
        client_secret: SecretStr,
        *,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = 30.0,
    ) -> None:
        self.settings = settings
        self._secret = client_secret
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._timeout = timeout
        self._token: str | None = None
        self._token_expires = 0.0
        base = urllib.parse.urlsplit(settings.base_url)
        if base.scheme != "https" and not settings.mock:
            raise ConnectorError("graph: the Graph address must be https")
        self._base_host = base.netloc

    def _check_url(self, url: str, *, same_host: bool) -> None:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" and not self.settings.mock:
            raise ConnectorError("graph: refusing a non-https address from the server")
        if same_host and parts.netloc != self._base_host:
            raise ConnectorError(f"graph: refusing a link to another host ({parts.netloc})")

    def _token_url(self) -> str:
        if self.settings.token_url:
            return self.settings.token_url
        tenant = urllib.parse.quote(self.settings.tenant_id, safe="")
        return f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"

    def _fetch_token(self) -> str:
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": self.settings.client_id,
                "client_secret": self._secret.get_secret_value(),
                "scope": SCOPE,
            }
        ).encode()
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": USER_AGENT,
        }
        status, _h, data = self._send("POST", self._token_url(), headers, body, MAX_JSON_BYTES)
        if status != 200:
            raise ConnectorError(
                f"graph: sign-in failed with HTTP {status}; check the tenant, client id and secret"
            )
        try:
            token = TokenResponse.model_validate_json(data)
        except ValidationError as exc:
            raise ConnectorError("graph: unreadable sign-in response") from exc
        self._token = token.access_token
        self._token_expires = self._clock() + max(token.expires_in - 60, 0)
        return self._token

    def _bearer(self) -> str:
        if self._token is None or self._clock() >= self._token_expires:
            return self._fetch_token()
        return self._token

    def _send(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, limit: int
    ) -> tuple[int, dict[str, str], bytes]:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            status, resp_headers, data = self._transport(
                method, url, headers, body, self._timeout, limit
            )
            if status in {429, 502, 503, 504} and attempt < MAX_ATTEMPTS:
                lowered = {k.lower(): v for k, v in resp_headers.items()}
                try:
                    wait = float(lowered.get("retry-after", ""))
                except ValueError:
                    wait = 2.0**attempt
                self._sleep(min(wait, 30.0))
                continue
            return status, resp_headers, data
        raise AssertionError("unreachable")  # pragma: no cover

    def get_json(self, url: str, *, same_host: bool = True) -> dict[str, Any]:
        self._check_url(url, same_host=same_host)
        for signed_in_again in (False, True):
            headers = {
                "Authorization": f"Bearer {self._bearer()}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            }
            status, _h, data = self._send("GET", url, headers, None, MAX_JSON_BYTES)
            if status == 401 and not signed_in_again:
                self._token = None
                continue
            break
        if status == 404:
            raise FileNotFoundError(url)
        if status != 200:
            raise ConnectorError(f"graph: HTTP {status} for {urllib.parse.urlsplit(url).path}")
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ConnectorError("graph: unreadable response") from exc
        if not isinstance(parsed, dict):
            raise ConnectorError("graph: unexpected response shape")
        return parsed

    def download(self, url: str, max_bytes: int) -> bytes:
        """Fetch a file from the short-lived address Graph gives for it, with no Authorization."""
        self._check_url(url, same_host=False)
        headers = {"User-Agent": USER_AGENT}
        status, _h, data = self._send("GET", url, headers, None, max_bytes)
        if status != 200:
            raise ConnectorError(f"graph: download failed with HTTP {status}")
        if len(data) > max_bytes:
            raise ConnectorError(f"graph: file is larger than {max_bytes} bytes")
        return data


# ---- the connector ----------------------------------------------------------------------


def _parse[T: BaseModel](model: type[T], raw: dict[str, Any], what: str) -> T:
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ConnectorError(f"graph: unexpected {what} shape: {exc.errors()[0]['msg']}") from exc


def _date(value: Any) -> date | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()


class SharePointConnector:
    def __init__(
        self,
        client: GraphClient,
        principals: PrincipalMap,
        source: str = "sharepoint",
        max_bytes: int = MAX_FILE_BYTES,
    ) -> None:
        self.client = client
        self.principals = principals
        self.source = source
        self.max_bytes = max_bytes
        self._ids: dict[str, str] = {}

    def _url(self, path: str, **query: str) -> str:
        base = self.client.settings.base_url.rstrip("/")
        drive = urllib.parse.quote(self.client.settings.drive_id, safe="")
        suffix = ("?" + urllib.parse.urlencode(query, safe="$(),=")) if query else ""
        return f"{base}/drives/{drive}{path}{suffix}"

    def _children(self, folder_id: str | None) -> Iterator[DriveItem]:
        path = "/root/children" if folder_id is None else f"/items/{folder_id}/children"
        url: str | None = self._url(
            path,
            **{"$expand": "listItem($expand=fields)", "$top": str(self.client.settings.page_size)},
        )
        while url:
            page = _parse(ItemPage, self.client.get_json(url), "folder listing")
            yield from page.value
            url = page.next_link

    def _readers(self, item_id: str) -> tuple[str, ...]:
        acl: set[str] = set()
        url: str | None = self._url(f"/items/{item_id}/permissions")
        while url:
            page = _parse(PermissionPage, self.client.get_json(url), "permissions")
            for permission in page.value:
                if permission.link is not None or permission.grantedToV2 is None:
                    continue  # sharing links and anonymous grants never confer access
                if not READ_ROLES.intersection(permission.roles):
                    continue
                if (principal := self.principals.resolve(permission.grantedToV2)) is not None:
                    acl.add(principal)
            url = page.next_link
        return tuple(sorted(acl))

    def _to_item(self, drive_item: DriveItem, uri: str) -> SourceItem | None:
        names = self.client.settings.fields
        fields = drive_item.listItem.fields if drive_item.listItem else {}
        department = str(fields.get(names.department) or "").strip().lower()
        sensitivity = str(fields.get(names.sensitivity) or "").strip().lower()
        if not department or not sensitivity:
            log.warning(
                "skipping %s: no %s or %s column value", uri, names.department, names.sensitivity
            )
            return None
        try:
            acl = self._readers(drive_item.id)
        except FileNotFoundError:
            log.info("%s disappeared while it was being listed; treating it as deleted", uri)
            return None
        if not acl:
            log.warning("skipping %s: no permission maps to a known principal", uri)
            return None
        try:
            return SourceItem(
                source=self.source,
                uri=uri,
                title=str(fields.get(names.title) or drive_item.name),
                doc_type=Path(drive_item.name).suffix.lstrip(".").lower(),
                last_modified=drive_item.lastModifiedDateTime,
                acl=acl,
                department=department,
                sensitivity=sensitivity,  # type: ignore[arg-type,unused-ignore]
                series_id=fields.get(names.series_id) or None,
                version=fields.get(names.version) or None,
                effective_date=_date(fields.get(names.effective_date)),
                valid_until=_date(fields.get(names.valid_until)),
                region=fields.get(names.region) or None,
            )
        except (ValidationError, ValueError) as exc:
            log.warning("skipping %s: %s", uri, exc)
            return None

    def list_items(self) -> Iterator[SourceItem]:
        # Built completely first: a failure anywhere raises, and the pipeline then leaves the index
        # alone instead of treating the files not yet reached as deleted.
        found: list[SourceItem] = []
        ids: dict[str, str] = {}
        pending: list[tuple[str | None, str, int]] = [(None, "", 0)]
        while pending:
            folder_id, prefix, depth = pending.pop()
            if depth > MAX_DEPTH:
                raise ConnectorError(f"graph: folders nested deeper than {MAX_DEPTH}")
            for child in self._children(folder_id):
                if child.deleted is not None:
                    continue
                uri = f"{prefix}{child.name}"
                if child.folder is not None:
                    pending.append((child.id, f"{uri}/", depth + 1))
                elif child.file is not None:
                    if not safe_relative_path(uri):
                        log.warning("skipping %r: not a usable path", uri)
                        continue
                    item = self._to_item(child, uri)
                    if item is not None:
                        found.append(item)
                        ids[uri] = child.id
                if len(found) > MAX_ITEMS:
                    raise ConnectorError(f"graph: more than {MAX_ITEMS} files")
        self._ids = ids
        yield from found

    def read(self, item: SourceItem) -> bytes:
        item_id = self._ids.get(item.uri)
        if item_id is None:
            raise ConnectorError(f"graph: {item.uri} was not listed in this run")
        try:
            meta = _parse(DriveItem, self.client.get_json(self._url(f"/items/{item_id}")), "item")
        except FileNotFoundError as exc:
            raise ConnectorError(f"graph: {item.uri} no longer exists") from exc
        if not meta.download_url:
            raise ConnectorError(f"graph: no download address for {item.uri}")
        return self.client.download(meta.download_url, self.max_bytes)
