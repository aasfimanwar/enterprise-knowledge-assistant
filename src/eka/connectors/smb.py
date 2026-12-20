"""SMB file access (smbprotocol's ``smbclient``). Install with the ``connectors`` extra.

SMB signing is required. Encryption can be required too, if the server supports SMB 3.
"""

from __future__ import annotations

import errno
from typing import Any

from pydantic import SecretStr

from eka.connectors.base import ConnectorError


class SmbFs:
    def __init__(
        self,
        server: str,
        share: str,
        username: str,
        password: SecretStr,
        *,
        port: int = 445,
        root: str = "",
        encrypt: bool = False,
        timeout: float = 15.0,
        client: Any = None,
    ) -> None:
        self._server = server
        self._share = share
        self._root = root.strip("/\\")
        self._creds = (username, password, port, encrypt, timeout)
        self._client: Any = client
        self._registered = client is not None

    def _smb(self) -> Any:
        if self._client is None:
            import smbclient

            self._client = smbclient
        if not self._registered:
            username, password, port, encrypt, timeout = self._creds
            try:
                self._client.register_session(
                    self._server,
                    username=username,
                    password=password.get_secret_value(),
                    port=port,
                    encrypt=encrypt,
                    connection_timeout=timeout,
                    require_signing=True,
                )
            except OSError as exc:
                raise ConnectorError(
                    f"smb: cannot connect to {self._server}:{port}: {exc}"
                ) from exc
            except Exception as exc:  # smbprotocol raises its own families of errors
                raise ConnectorError(f"smb: cannot sign in to {self._server}: {exc}") from exc
            self._registered = True
        return self._client

    def _unc(self, path: str) -> str:
        parts = [p for p in (self._root, path.replace("/", "\\")) if p]
        return "\\\\" + "\\".join([self._server, self._share, *parts])

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        smb = self._smb()
        unc = self._unc(path)
        try:
            if smb.stat(unc).st_size > max_bytes:
                raise ConnectorError(f"smb: {path} is larger than {max_bytes} bytes")
            with smb.open_file(unc, mode="rb") as handle:
                return bytes(handle.read(max_bytes + 1))
        except ConnectorError:
            raise
        except OSError as exc:
            raise ConnectorError(f"smb: cannot read {path}: {exc}") from exc

    def exists(self, path: str) -> bool:
        smb = self._smb()
        try:
            smb.stat(self._unc(path))
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return False
            raise ConnectorError(f"smb: cannot check {path}: {exc}") from exc
        return True

    def close(self) -> None:
        if self._client is not None and self._registered:
            self._client.delete_session(self._server, port=self._creds[2])
            self._registered = False
