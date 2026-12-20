"""Every connector feeds the real pipeline and ends up with the same index as the local one.

Over the full synthetic corpus: same documents, same chunks, same access lists, and the zero-leak
sweep passes on each. Also the failure rules: a failed listing never deletes anything, and a file
removed at the source is removed from the index.
"""

from __future__ import annotations

import errno
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from eka.connectors.base import Connector, ConnectorError
from eka.connectors.graph import GraphClient, GraphSettings, PrincipalMap, SharePointConnector
from eka.connectors.graph_mock import (
    CLIENT_ID,
    CLIENT_SECRET,
    DRIVE,
    TENANT,
    MockGraph,
    principal_map_for,
)
from eka.connectors.local_files import LocalFilesConnector
from eka.connectors.remote import ManifestRemoteConnector
from eka.connectors.s3 import S3Client, S3Fs
from eka.connectors.smb import SmbFs
from eka.corpus.generate import DIRECTORY_MODEL
from eka.principals import acl_allows, principals_for
from eka.retrieval.baseline import DenseRetriever
from tests.helpers import Stack

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
FACTS = Path(__file__).resolve().parents[2] / "corpus" / "ground_truth" / "planted_facts.jsonl"
SOURCE = "synthetic"  # the same source name everywhere, so document ids are comparable


def sharepoint(root: Path) -> Connector:
    mock = MockGraph(root, page_size=40)

    def transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, dict[str, str], bytes]:
        return mock.handle(method, url, headers, body)

    settings = GraphSettings(
        base_url="http://graph.test/v1.0",
        token_url=f"http://graph.test/{TENANT}/oauth2/v2.0/token",
        tenant_id=TENANT,
        client_id=CLIENT_ID,
        drive_id=DRIVE,
        mock=True,
    )
    client = GraphClient(settings, SecretStr(CLIENT_SECRET), transport=transport)
    return SharePointConnector(client, PrincipalMap(principal_map_for(mock.items)), source=SOURCE)


def s3(root: Path) -> Connector:
    def transport(
        method: str, url: str, headers: dict[str, str], body: bytes | None, t: float, n: int
    ) -> tuple[int, bytes]:
        assert "Authorization" in headers
        key = url.split("/", 4)[4].replace("%20", " ")
        path = root / key
        if not path.is_file():
            return 404, b""
        return 200, b"" if method == "HEAD" else path.read_bytes()

    client = S3Client("https://store.test", "corpus", "k", SecretStr("s"), transport=transport)
    return ManifestRemoteConnector(S3Fs(client), source=SOURCE)


class DirFs:
    """Stands in for an SFTP or SMB server: a folder behind the two ``RemoteFs`` calls."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        try:
            return (self.root / path).read_bytes()
        except OSError as exc:
            raise ConnectorError(str(exc)) from exc

    def exists(self, path: str) -> bool:
        return (self.root / path).is_file()


def folder(root: Path) -> Connector:
    return ManifestRemoteConnector(DirFs(root), source=SOURCE)


def fake_smb_client(root: Path) -> Any:
    def real(unc: str) -> Path:
        parts = unc.lstrip("\\").split("\\")
        assert parts[:2] == ["files.test", "corpus"], unc
        return root.joinpath(*parts[2:])

    def stat(unc: str) -> SimpleNamespace:
        try:
            return SimpleNamespace(st_size=real(unc).stat().st_size)
        except FileNotFoundError as exc:
            raise OSError(errno.ENOENT, "no such file") from exc

    return SimpleNamespace(
        stat=stat,
        open_file=lambda unc, mode: real(unc).open(mode),
        register_session=lambda *a, **k: None,
        delete_session=lambda *a, **k: None,
    )


def smb(root: Path) -> Connector:
    fs = SmbFs("files.test", "corpus", "u", SecretStr("p"), client=fake_smb_client(root))
    return ManifestRemoteConnector(fs, source=SOURCE)


BUILDERS: dict[str, Callable[[Path], Connector]] = {
    "sharepoint": sharepoint,
    "s3": s3,
    "folder": folder,
    "smb": smb,
}


@pytest.fixture(scope="module")
def local() -> Iterator[Stack]:
    stack = Stack(CORPUS, source=SOURCE)
    stack.run()
    yield stack
    stack.close()


@pytest.fixture(scope="module", params=sorted(BUILDERS))
def via(request: pytest.FixtureRequest) -> Iterator[Stack]:
    stack = Stack(CORPUS, source=SOURCE)
    report = stack.run(BUILDERS[request.param](CORPUS))
    assert report.failed == 0, report.failures
    yield stack
    stack.close()


def chunk_ids(stack: Stack) -> set[str]:
    return {r.id for r in stack.store.records()}


def test_the_index_is_the_same_as_the_local_one(via: Stack, local: Stack) -> None:
    assert via.state.active_doc_ids() == local.state.active_doc_ids()
    assert chunk_ids(via) == chunk_ids(local)
    for doc_id in local.state.active_doc_ids():
        assert sorted(via.state.acl_for(doc_id) or ()) == sorted(local.state.acl_for(doc_id) or ())
    assert via.state.index_version() == local.state.index_version()


def test_no_user_can_retrieve_a_document_they_may_not_read(via: Stack) -> None:
    facts = [json.loads(line) for line in FACTS.read_text(encoding="utf-8").splitlines()]
    retriever = DenseRetriever(via.embedder, via.store, via.state)
    checked = 0
    for user in DIRECTORY_MODEL.users.values():
        principals = principals_for(user)
        for fact in facts[::3]:
            result = retriever.retrieve(fact["question"], principals, top_k=10)
            assert result.acl_dropped == 0, (user.user_id, fact["id"])
            for chunk in result.chunks:
                acl = via.state.acl_for(chunk.doc_id)
                assert acl is not None and acl_allows(acl, principals)
                checked += 1
    assert checked > 1000


def test_running_again_changes_nothing(via: Stack) -> None:
    report = via.run(sharepoint(CORPUS))
    assert report.added == report.updated == report.deleted == 0
    assert report.unchanged == len(via.state.active_doc_ids())


def copy_corpus(tmp_path: Path) -> Path:
    import shutil

    shutil.copytree(CORPUS, tmp_path / "c")
    return tmp_path / "c"


@pytest.mark.parametrize("kind", ["folder", "s3", "smb"])
def test_a_file_removed_at_the_source_is_removed_from_the_index(kind: str, tmp_path: Path) -> None:
    root = copy_corpus(tmp_path)
    stack = Stack(root, source=SOURCE)
    stack.run(BUILDERS[kind](root))
    before = len(stack.state.active_doc_ids())
    victim = next(iter(LocalFilesConnector(root, source=SOURCE).list_items()))
    (root / victim.uri).unlink()
    report = stack.run(BUILDERS[kind](root))
    assert report.deleted == 1
    assert len(stack.state.active_doc_ids()) == before - 1
    stack.close()


def test_a_failed_listing_leaves_the_index_exactly_as_it_was(tmp_path: Path) -> None:
    root = copy_corpus(tmp_path)
    stack = Stack(root, source=SOURCE)
    stack.run(sharepoint(root))
    version = stack.state.index_version()
    count = stack.store.count()
    broken = sharepoint(root)
    assert isinstance(broken, SharePointConnector)
    original = broken.client._transport
    calls = {"n": 0}

    def failing(*args: Any) -> tuple[int, dict[str, str], bytes]:
        calls["n"] += 1
        if calls["n"] > 30:
            return 503, {}, b""
        return original(*args)

    broken.client._transport = failing
    broken.client._sleep = lambda _s: None
    with pytest.raises(ConnectorError):
        stack.run(broken)
    assert stack.state.index_version() == version
    assert stack.store.count() == count
    stack.close()


def test_an_item_whose_permissions_changed_is_reindexed_with_the_new_access(
    tmp_path: Path,
) -> None:
    root = copy_corpus(tmp_path)
    stack = Stack(root, source=SOURCE)
    stack.run(folder(root))
    manifest = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    target = rows[0]
    target["acl"] = ["group:legal"]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    report = stack.run(folder(root))
    assert report.updated == 1
    doc_id = next(
        i.doc_id
        for i in LocalFilesConnector(root, source=SOURCE).list_items()
        if i.uri == target["path"]
    )
    assert stack.state.acl_for(doc_id) == ("group:legal",)
    stack.close()
