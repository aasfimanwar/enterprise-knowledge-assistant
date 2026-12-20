"""SftpFs against a real OpenSSH server on a random local port (skipped if OpenSSH is missing)."""

from __future__ import annotations

import getpass
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from eka.connectors.base import ConnectorError
from eka.connectors.local_files import LocalFilesConnector
from eka.connectors.manifest import MANIFEST_NAME
from eka.connectors.remote import ManifestRemoteConnector
from eka.connectors.sftp import SftpFs

SSHD = shutil.which("sshd") or "/usr/sbin/sshd"
SFTP_SERVER = "/usr/lib/openssh/sftp-server"
CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"

pytestmark = pytest.mark.skipif(
    not (Path(SSHD).exists() and Path(SFTP_SERVER).exists() and shutil.which("ssh-keygen")),
    reason="OpenSSH server is not installed",
)


@dataclass
class Server:
    port: int
    root: Path
    client_key: Path
    known_hosts: Path


def _keygen(path: Path) -> None:
    subprocess.run(  # noqa: S603
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)],  # noqa: S607
        check=True,
    )


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    base = tmp_path_factory.mktemp("sshd")
    root = base / "share"
    root.mkdir()
    for line in (CORPUS / MANIFEST_NAME).read_text(encoding="utf-8").splitlines()[:6]:
        (root / MANIFEST_NAME).open("a", encoding="utf-8").write(line + "\n")
    import json

    for line in (root / MANIFEST_NAME).read_text(encoding="utf-8").splitlines():
        rel = json.loads(line)["path"]
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CORPUS / rel, root / rel)
    _keygen(base / "host")
    _keygen(base / "client")
    (base / "authorized").write_text((base / "client.pub").read_text(), encoding="utf-8")
    (base / "authorized").chmod(0o600)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = base / "sshd_config"
    config.write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {base / 'host'}\n"
        f"PidFile {base / 'sshd.pid'}\nAuthorizedKeysFile {base / 'authorized'}\n"
        "PasswordAuthentication no\nPubkeyAuthentication yes\nUsePAM no\nStrictModes no\n"
        f"AllowUsers {getpass.getuser()}\nSubsystem sftp {SFTP_SERVER}\n",
        encoding="utf-8",
    )
    try:
        os.makedirs("/run/sshd", exist_ok=True)
    except PermissionError:
        pytest.skip("cannot create /run/sshd without root")
    proc = subprocess.Popen([SSHD, "-D", "-e", "-f", str(config)], stderr=subprocess.DEVNULL)  # noqa: S603
    try:
        for _ in range(60):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.skip("sshd did not start in this environment")
        yield Server(port, root, base / "client", base / "known_hosts")
    finally:
        proc.terminate()
        proc.wait(5)


def fs(server: Server, known_hosts: Path | None = None, accept: bool = False) -> SftpFs:
    return SftpFs(
        "127.0.0.1",
        getpass.getuser(),
        port=server.port,
        key_path=server.client_key,
        root=str(server.root),
        known_hosts=known_hosts or server.known_hosts,
        accept_new_host_key=accept,
        timeout=5,
    )


def test_listing_matches_the_manifest_and_bytes_match_the_files(server: Server) -> None:
    connector = ManifestRemoteConnector(fs(server, accept=True), source="sftp-test")
    items = list(connector.list_items())
    assert len(items) == 6
    expected = {i.uri: i for i in LocalFilesConnector(server.root, source="sftp-test").list_items()}
    assert {i.uri: i for i in items} == expected
    first = items[0]
    assert connector.read(first) == (server.root / first.uri).read_bytes()
    connector.fs.close()  # type: ignore[attr-defined]


def test_a_file_removed_on_the_server_is_no_longer_listed(server: Server) -> None:
    connector = ManifestRemoteConnector(fs(server, accept=True), source="s")
    victim = next(iter(connector.list_items()))
    hidden = server.root / (victim.uri + ".hidden")
    (server.root / victim.uri).rename(hidden)
    try:
        assert victim.uri not in {i.uri for i in connector.list_items()}
    finally:
        hidden.rename(server.root / victim.uri)


def test_the_host_key_is_checked(server: Server, tmp_path: Path) -> None:
    unknown = tmp_path / "empty_known_hosts"
    with pytest.raises(ConnectorError, match="known-hosts"):
        fs(server, known_hosts=unknown).exists(MANIFEST_NAME)
    fs(server, known_hosts=unknown, accept=True).exists(MANIFEST_NAME)  # records the key
    assert fs(server, known_hosts=unknown).exists(MANIFEST_NAME)  # now trusted
    wrong = tmp_path / "wrong_known_hosts"
    other = tmp_path / "other"
    _keygen(other)
    key = (tmp_path / "other.pub").read_text(encoding="utf-8").split()
    wrong.write_text(f"[127.0.0.1]:{server.port} {key[0]} {key[1]}\n", encoding="utf-8")
    with pytest.raises(ConnectorError):
        fs(server, known_hosts=wrong).exists(MANIFEST_NAME)


def test_oversized_and_missing_files_are_connector_errors(server: Server) -> None:
    f = fs(server, accept=True)
    with pytest.raises(ConnectorError, match="larger than"):
        f.read_bytes(MANIFEST_NAME, 10)
    with pytest.raises(ConnectorError, match="cannot read"):
        f.read_bytes("nope.txt", 1000)
    assert not f.exists("nope.txt")
    f.close()
