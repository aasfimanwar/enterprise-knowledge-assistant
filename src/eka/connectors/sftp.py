"""SFTP file access (paramiko). Install with the ``connectors`` extra.

The server's host key is checked against a known-hosts file you control. A server not in that file
is refused unless ``accept_new_host_key`` is set, which records the key on first use and says so.
"""

from __future__ import annotations

import errno
import logging
import posixpath
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from eka.connectors.base import ConnectorError

log = logging.getLogger(__name__)


class SftpFs:
    def __init__(
        self,
        host: str,
        username: str,
        *,
        port: int = 22,
        password: SecretStr | None = None,
        key_path: Path | None = None,
        root: str = "",
        known_hosts: Path,
        accept_new_host_key: bool = False,
        timeout: float = 15.0,
        client: Any = None,
    ) -> None:
        self._args = (host, port, username, password, key_path, known_hosts, accept_new_host_key)
        self._root = root.strip("/")
        self._timeout = timeout
        self._ssh: Any = None
        self._sftp: Any = client

    def _connect(self) -> Any:
        if self._sftp is not None:
            return self._sftp
        import paramiko

        host, port, username, password, key_path, known_hosts, accept_new = self._args
        if password is None and key_path is None:
            raise ConnectorError("sftp: set a password or a key file")
        ssh = paramiko.SSHClient()
        if known_hosts.exists():
            ssh.load_host_keys(str(known_hosts))
        ssh.set_missing_host_key_policy(
            paramiko.AutoAddPolicy() if accept_new else paramiko.RejectPolicy()
        )
        try:
            ssh.connect(
                host,
                port=port,
                username=username,
                password=password.get_secret_value() if password else None,
                key_filename=str(key_path) if key_path else None,
                look_for_keys=False,
                allow_agent=False,
                timeout=self._timeout,
                banner_timeout=self._timeout,
                auth_timeout=self._timeout,
            )
        except paramiko.SSHException as exc:
            hint = (
                " (add its key to the known-hosts file or pass the accept flag)"
                if ("not found in known_hosts" in str(exc))
                else ""
            )
            raise ConnectorError(f"sftp: cannot connect to {host}:{port}: {exc}{hint}") from exc
        except OSError as exc:
            raise ConnectorError(f"sftp: cannot connect to {host}:{port}: {exc}") from exc
        if accept_new:
            known_hosts.parent.mkdir(parents=True, exist_ok=True)
            ssh.save_host_keys(str(known_hosts))
            log.warning("sftp: host key for %s recorded in %s on first use", host, known_hosts)
        self._ssh = ssh
        self._sftp = ssh.open_sftp()
        self._sftp.get_channel().settimeout(self._timeout)
        return self._sftp

    def _full(self, path: str) -> str:
        return posixpath.join("/", self._root, path) if self._root else path

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        sftp = self._connect()
        full = self._full(path)
        try:
            if sftp.stat(full).st_size > max_bytes:
                raise ConnectorError(f"sftp: {path} is larger than {max_bytes} bytes")
            with sftp.open(full, "rb") as handle:
                return bytes(handle.read(max_bytes + 1))
        except ConnectorError:
            raise
        except (OSError, EOFError) as exc:
            raise ConnectorError(f"sftp: cannot read {path}: {exc}") from exc

    def exists(self, path: str) -> bool:
        sftp = self._connect()
        try:
            sftp.stat(self._full(path))
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return False
            raise ConnectorError(f"sftp: cannot check {path}: {exc}") from exc
        return True

    def close(self) -> None:
        for handle in (self._sftp, self._ssh):
            if handle is not None:
                handle.close()
        self._sftp = self._ssh = None
