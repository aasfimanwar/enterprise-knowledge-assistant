"""The manifest's deny-by-default rules, the remote connector's listing rules, and SMB errors."""

from __future__ import annotations

import errno
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from eka.connectors.base import ConnectorError
from eka.connectors.manifest import parse_manifest, safe_relative_path
from eka.connectors.remote import ManifestRemoteConnector
from eka.connectors.smb import SmbFs


def line(path: str, **over: Any) -> str:
    entry: dict[str, Any] = {
        "path": path,
        "title": "T",
        "department": "hr",
        "sensitivity": "internal",
        "acl": ["group:hr"],
        "last_modified": "2025-03-01T09:00:00+00:00",
    }
    entry.update(over)
    return json.dumps(entry)


@pytest.mark.parametrize(
    ("path", "ok"),
    [
        ("hr/a.txt", True),
        ("a.txt", True),
        ("../a.txt", False),
        ("hr/../../a.txt", False),
        ("/etc/passwd", False),
        ("hr\\a.txt", False),
        ("./a.txt", False),
        ("hr//a.txt", False),
        ("hr/a.txt/", False),
        ("", False),
        ("a\x00.txt", False),
    ],
)
def test_only_paths_that_stay_inside_the_share_are_usable(path: str, ok: bool) -> None:
    assert safe_relative_path(path) is ok


def test_bad_lines_unsafe_paths_and_empty_acls_are_skipped() -> None:
    text = "\n".join(
        [
            line("ok.txt"),
            "not json",
            line("../escape.txt"),
            line("noacl.txt", acl=[]),
            line("badlevel.txt", sensitivity="top secret"),
            json.dumps({"path": "missing-fields.txt"}),
            "",
            line("ok2.txt"),
        ]
    )
    assert [i.uri for i in parse_manifest(text, "s")] == ["ok.txt", "ok2.txt"]


def test_a_path_listed_twice_is_not_indexed_at_all() -> None:
    text = "\n".join([line("a.txt"), line("b.txt"), line("a.txt", acl=["*"])])
    assert [i.uri for i in parse_manifest(text, "s")] == ["b.txt"]


class Files:
    def __init__(self, files: dict[str, bytes], broken: set[str] | None = None) -> None:
        self.files = files
        self.broken = broken or set()

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        if path not in self.files:
            raise ConnectorError(f"missing {path}")
        return self.files[path]

    def exists(self, path: str) -> bool:
        if path in self.broken:
            raise ConnectorError("server error")
        return path in self.files


def test_the_listing_drops_files_the_server_no_longer_has() -> None:
    manifest = "\n".join([line("a.txt"), line("gone.txt")]).encode()
    connector = ManifestRemoteConnector(Files({"manifest.jsonl": manifest, "a.txt": b"x"}), "s")
    assert [i.uri for i in connector.list_items()] == ["a.txt"]


def test_a_server_error_while_listing_raises_instead_of_dropping_files() -> None:
    manifest = "\n".join([line("a.txt"), line("b.txt")]).encode()
    fs = Files({"manifest.jsonl": manifest, "a.txt": b"x", "b.txt": b"y"}, broken={"b.txt"})
    with pytest.raises(ConnectorError):
        list(ManifestRemoteConnector(fs, "s").list_items())


def test_a_missing_or_unreadable_manifest_means_nothing_is_indexed() -> None:
    with pytest.raises(ConnectorError):
        list(ManifestRemoteConnector(Files({}), "s").list_items())
    with pytest.raises(ConnectorError, match="UTF-8"):
        list(ManifestRemoteConnector(Files({"manifest.jsonl": b"\xff\xfe"}), "s").list_items())


class SmbModule:
    def __init__(self) -> None:
        self.sessions: list[tuple[str, dict[str, Any]]] = []
        self.opened: list[str] = []
        self.size = 5
        self.errno_on_stat: int | None = None
        self.register_error: Exception | None = None

    def register_session(self, server: str, **kw: Any) -> None:
        if self.register_error:
            raise self.register_error
        self.sessions.append((server, kw))

    def delete_session(self, server: str, port: int = 445) -> None:
        self.sessions.clear()

    def stat(self, unc: str) -> SimpleNamespace:
        if self.errno_on_stat:
            raise OSError(self.errno_on_stat, "nope")
        return SimpleNamespace(st_size=self.size)

    def open_file(self, unc: str, mode: str) -> Any:
        self.opened.append(unc)
        from io import BytesIO

        return BytesIO(b"hello")


def smb(module: SmbModule, **kw: Any) -> SmbFs:
    return SmbFs("srv", "Shared", "eka", SecretStr("pw"), client=module, **kw)


def test_smb_paths_sign_in_options_and_reads() -> None:
    module = SmbModule()
    fs = SmbFs("srv", "Shared", "eka", SecretStr("pw"), root="docs/", client=None)
    fs._client = module  # real sessions are made on first use; the fake has none to make
    fs._registered = False
    assert fs.read_bytes("hr/a.txt", 100) == b"hello"
    assert module.opened == ["\\\\srv\\Shared\\docs\\hr\\a.txt"]
    ((server, options),) = module.sessions
    assert server == "srv" and options["require_signing"] is True
    assert options["password"] == "pw"  # noqa: S105


def test_smb_missing_files_oversize_and_failures() -> None:
    module = SmbModule()
    fs = smb(module)
    module.errno_on_stat = errno.ENOENT
    assert fs.exists("a.txt") is False
    module.errno_on_stat = errno.EACCES
    with pytest.raises(ConnectorError, match="cannot check"):
        fs.exists("a.txt")
    with pytest.raises(ConnectorError, match="cannot read"):
        fs.read_bytes("a.txt", 100)
    module.errno_on_stat = None
    module.size = 500
    with pytest.raises(ConnectorError, match="larger than"):
        fs.read_bytes("a.txt", 100)


def test_smb_sign_in_failures_become_connector_errors() -> None:
    module = SmbModule()
    module.register_error = RuntimeError("logon failure")
    fs = SmbFs("srv", "Shared", "eka", SecretStr("pw"), client=module)
    fs._registered = False
    with pytest.raises(ConnectorError, match="cannot sign in"):
        fs.exists("a.txt")
    module.register_error = ConnectionRefusedError("refused")
    with pytest.raises(ConnectorError, match="cannot connect"):
        fs.exists("a.txt")
