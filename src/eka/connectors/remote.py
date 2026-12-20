"""One connector for every file server that cannot carry ACLs itself (SFTP, SMB, S3).

The file server provides bytes; ``manifest.jsonl`` at its root provides who may read them. Whoever
can write the manifest decides access, so it must be writable only by the people who administer
the share. That is a limit of these sources, recorded in ADR-026.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Protocol

from eka.connectors.base import ConnectorError
from eka.connectors.manifest import MANIFEST_NAME, parse_manifest
from eka.documents import SourceItem

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 50 * 1024 * 1024


class RemoteFs(Protocol):
    """The three things a file server has to do for us. Paths are relative and use ``/``."""

    def read_bytes(self, path: str, max_bytes: int) -> bytes:
        """The contents. Raises ``ConnectorError`` if it is missing, too large or unreadable."""
        ...

    def exists(self, path: str) -> bool:
        """False only when the server says the file is not there. Any other failure raises."""
        ...


class ManifestRemoteConnector:
    def __init__(self, fs: RemoteFs, source: str, max_bytes: int = MAX_FILE_BYTES) -> None:
        self.fs = fs
        self.source = source
        self.max_bytes = max_bytes

    def list_items(self) -> Iterator[SourceItem]:
        # The whole listing is built before anything is returned. If any step fails, nothing is
        # returned and the pipeline does not mistake the missing documents for deleted ones.
        try:
            text = self.fs.read_bytes(MANIFEST_NAME, self.max_bytes).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConnectorError(f"{MANIFEST_NAME} is not UTF-8: {exc}") from exc
        listed = parse_manifest(text, self.source)
        present: list[SourceItem] = []
        for item in listed:
            if self.fs.exists(item.uri):
                present.append(item)
            else:
                log.info(
                    "%s is in the manifest but not on the server; treating it as deleted", item.uri
                )
        yield from present

    def read(self, item: SourceItem) -> bytes:
        return self.fs.read_bytes(item.uri, self.max_bytes)
