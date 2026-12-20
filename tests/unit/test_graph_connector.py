"""The SharePoint connector against the mock Graph: parity with the manifest, and what it skips."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from eka.connectors.base import ConnectorError
from eka.connectors.graph import (
    DriveItem,
    GrantedToV2,
    GraphClient,
    GraphSettings,
    ItemPage,
    Permission,
    PermissionPage,
    PrincipalMap,
    SharePointConnector,
)
from eka.connectors.graph_mock import (
    CLIENT_ID,
    CLIENT_SECRET,
    DRIVE,
    TENANT,
    MockGraph,
    principal_map_for,
    principal_map_yaml,
)
from eka.connectors.local_files import LocalFilesConnector

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
BASE = "http://graph.test/v1.0"


def settings(**kw: object) -> GraphSettings:
    return GraphSettings(
        base_url=BASE,
        token_url=f"http://graph.test/{TENANT}/oauth2/v2.0/token",
        tenant_id=TENANT,
        client_id=CLIENT_ID,
        drive_id=DRIVE,
        mock=True,
        page_size=25,
        **kw,
    )


def connector(
    mock: MockGraph, secret: str = CLIENT_SECRET, principals: dict[str, str] | None = None
) -> SharePointConnector:
    def transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, dict[str, str], bytes]:
        return mock.handle(method, url, headers, body)

    client = GraphClient(settings(), SecretStr(secret), transport=transport, sleep=lambda _s: None)
    mapping = principals if principals is not None else principal_map_for(mock.items)
    return SharePointConnector(client, PrincipalMap(mapping), source="sharepoint")


@pytest.fixture(scope="module")
def mock() -> MockGraph:
    return MockGraph(CORPUS)


def test_listing_matches_the_manifest_exactly(mock: MockGraph) -> None:
    """Same files, same ACLs, same metadata as the local connector reads from the manifest."""
    found = {i.uri: i for i in connector(mock).list_items()}
    expected = {i.uri: i for i in LocalFilesConnector(CORPUS, source="sharepoint").list_items()}
    assert found.keys() == expected.keys()
    for uri, want in expected.items():
        got = found[uri]
        assert got.acl == tuple(sorted(want.acl)), uri
        assert (got.department, got.sensitivity, got.series_id, got.version) == (
            want.department,
            want.sensitivity,
            want.series_id,
            want.version,
        ), uri
        assert (got.effective_date, got.valid_until, got.region, got.title) == (
            want.effective_date,
            want.valid_until,
            want.region,
            want.title,
        ), uri
        assert got.last_modified == want.last_modified


def test_pages_were_followed_and_every_file_is_read_back_byte_for_byte(mock: MockGraph) -> None:
    mock.requests.clear()
    sp = connector(mock)
    items = list(sp.list_items())
    assert any("skiptoken" in r or r.endswith("children") for r in mock.requests)
    assert len(items) > 25  # more than one page
    for item in items[:15]:
        assert sp.read(item) == (CORPUS / item.uri).read_bytes()


def test_a_tiny_page_size_still_yields_the_whole_library() -> None:
    small = MockGraph(CORPUS, page_size=3)
    found = {i.uri: i.acl for i in connector(small).list_items()}
    expected = {i.uri: tuple(sorted(i.acl)) for i in small.items}
    assert found == expected
    assert sum("permissions" in r for r in small.requests) > len(expected)  # permissions page too


def test_sharing_links_guests_and_limited_access_grant_nothing(mock: MockGraph) -> None:
    """The mock puts all three on every file; the ACL must still equal the manifest's."""
    perms = mock._permissions(mock.items[0])
    kinds = {p["id"] for p in perms}
    assert {"link-org", "guest", "limited"} <= kinds or mock.items[0].acl == ("group:all-staff",)
    restricted = next(i for i in mock.items if "group:all-staff" not in i.acl)
    granted = {p["id"] for p in mock._permissions(restricted)}
    assert {"link-org", "guest", "limited"} <= granted
    got = next(i for i in connector(mock).list_items() if i.uri == restricted.uri)
    assert got.acl == tuple(sorted(restricted.acl))
    assert "group:all-staff" not in got.acl


def test_unmapped_identities_mean_the_file_is_not_indexed(mock: MockGraph) -> None:
    only_hr = {k: v for k, v in principal_map_for(mock.items).items() if v == "group:hr"}
    items = list(connector(mock, principals=only_hr).list_items())
    assert items
    assert all(i.acl == ("group:hr",) for i in items)
    assert not list(connector(mock, principals={}).list_items())


def test_a_wrong_secret_fails_the_whole_run(mock: MockGraph) -> None:
    with pytest.raises(ConnectorError, match="sign-in failed"):
        list(connector(mock, secret="wrong").list_items())  # noqa: S106


def test_throttling_is_waited_out_then_gives_up_without_a_partial_listing(
    mock: MockGraph,
) -> None:
    sp = connector(mock)
    mock.faults = [429, 503]
    assert list(sp.list_items())
    mock.faults = []
    sp2 = connector(mock)
    list(sp2.list_items())  # warms the token so the next faults hit data calls
    mock.faults = [429] * 20
    with pytest.raises(ConnectorError, match="HTTP 429"):
        list(sp2.list_items())
    mock.faults = []


def test_a_failure_halfway_raises_instead_of_returning_what_it_had(
    mock: MockGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = mock.handle
    seen = {"n": 0}

    def flaky(
        method: str, url: str, headers: dict[str, str], body: bytes | None, *rest: object
    ) -> tuple[int, dict[str, str], bytes]:
        seen["n"] += 1
        if seen["n"] > 40:
            return 500, {}, b"{}"
        return original(method, url, headers, body)

    monkeypatch.setattr(mock, "handle", flaky)
    with pytest.raises(ConnectorError):
        list(connector(mock).list_items())


def test_links_may_not_leave_the_graph_host_and_downloads_must_be_https_outside_mock() -> None:
    client = GraphClient(settings(), SecretStr("x"), transport=lambda *a: (200, {}, b"{}"))
    with pytest.raises(ConnectorError, match="another host"):
        client.get_json("http://evil.example/v1.0/drives/x/root/children")
    real = GraphSettings(tenant_id="t", client_id="c", drive_id="d")
    with pytest.raises(ConnectorError, match="https"):
        GraphClient(
            GraphSettings(
                base_url="http://graph.microsoft.com/v1.0",
                tenant_id="t",
                client_id="c",
                drive_id="d",
            ),
            SecretStr("x"),
        )
    secure = GraphClient(real, SecretStr("x"), transport=lambda *a: (200, {}, b"x"))
    with pytest.raises(ConnectorError, match="non-https"):
        secure.download("http://files.example/a", 10)


def test_the_download_request_carries_no_authorization(mock: MockGraph) -> None:
    sent: list[dict[str, str]] = []

    def transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, dict[str, str], bytes]:
        if "/download/" in url:
            sent.append(headers)
        return mock.handle(method, url, headers, body)

    client = GraphClient(settings(), SecretStr(CLIENT_SECRET), transport=transport)
    sp = SharePointConnector(client, PrincipalMap(principal_map_for(mock.items)))
    sp.read(next(iter(sp.list_items())))
    assert sent
    assert all("Authorization" not in h for h in sent)


def test_reading_something_not_listed_in_this_run_is_refused(mock: MockGraph) -> None:
    sp = connector(mock)
    item = next(iter(LocalFilesConnector(CORPUS, source="sharepoint").list_items()))
    with pytest.raises(ConnectorError, match="not listed"):
        sp.read(item)


# ---- contract: the mock and the connector agree on Graph's shapes ------------------------------


def test_every_mock_response_satisfies_the_connector_contract(mock: MockGraph) -> None:
    def get(path: str) -> dict[str, object]:
        status, _h, body = mock.handle(
            "GET",
            f"{BASE.replace('/v1.0', '')}{path}",
            {"Authorization": "Bearer mock-access-token"},
            None,
        )
        assert status == 200
        return json.loads(body)  # type: ignore[no-any-return]

    top = ItemPage.model_validate(get(f"/v1.0/drives/{DRIVE}/root/children"))
    folder = next(i for i in top.value if i.folder is not None)
    inner = ItemPage.model_validate(get(f"/v1.0/drives/{DRIVE}/items/{folder.id}/children"))
    file_item = next(i for i in inner.value if i.file is not None)
    assert file_item.listItem and file_item.listItem.fields["Department"]
    assert DriveItem.model_validate(get(f"/v1.0/drives/{DRIVE}/items/{file_item.id}")).download_url
    page = PermissionPage.model_validate(
        get(f"/v1.0/drives/{DRIVE}/items/{file_item.id}/permissions")
    )
    assert any(p.link for p in page.value)


def test_a_response_that_breaks_the_contract_is_a_connector_error(mock: MockGraph) -> None:
    def transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, dict[str, str], bytes]:
        if "token" in url:
            return mock.handle(method, url, headers, body)
        return 200, {}, json.dumps({"value": [{"id": "x"}]}).encode()  # no name, no date

    client = GraphClient(settings(), SecretStr(CLIENT_SECRET), transport=transport)
    sp = SharePointConnector(client, PrincipalMap({}))
    with pytest.raises(ConnectorError, match="unexpected folder listing shape"):
        list(sp.list_items())


def test_identity_matching_by_id_login_name_and_display_name_but_not_site_local_ids() -> None:
    mapping = PrincipalMap(
        {
            "GUID-1": "group:a",
            "Sales Team": "group:b",
            "i:0#.f|dana": "user:dana",
            "7": "user:wrong",
        }
    )
    assert mapping.resolve(GrantedToV2.model_validate({"group": {"id": "guid-1"}})) == "group:a"
    assert (
        mapping.resolve(
            GrantedToV2.model_validate({"siteGroup": {"id": "9", "displayName": "sales team"}})
        )
        == "group:b"
    )
    assert (
        mapping.resolve(
            GrantedToV2.model_validate({"siteUser": {"id": "7", "loginName": "i:0#.f|dana"}})
        )
        == "user:dana"
    )
    assert mapping.resolve(GrantedToV2.model_validate({"siteUser": {"id": "7"}})) is None
    assert Permission(id="1").grantedToV2 is None


def test_the_committed_mock_principal_map_is_what_the_mock_would_write(mock: MockGraph) -> None:
    committed = (CORPUS.parents[1] / "config" / "sharepoint-principals.mock.yaml").read_text(
        encoding="utf-8"
    )
    assert committed == principal_map_yaml(mock.items)
