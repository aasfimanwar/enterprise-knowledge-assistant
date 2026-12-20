"""Local-files connector. ACLs and authoring metadata come from ``manifest.jsonl``.

Files that are not listed in the manifest are never indexed: no ACL means no access.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from eka.connectors.base import ConnectorError
from eka.connectors.manifest import MANIFEST_NAME, parse_manifest
from eka.documents import SourceItem


class LocalFilesConnector:
    def __init__(self, root: Path, source: str = "local") -> None:
        self.root = root
        self.source = source

    def _manifest_path(self) -> Path:
        return self.root / MANIFEST_NAME

    def list_items(self) -> Iterator[SourceItem]:
        manifest = self._manifest_path()
        if not manifest.exists():
            raise ConnectorError(f"no {MANIFEST_NAME} in {self.root}; nothing may be indexed")
        yield from parse_manifest(manifest.read_text(encoding="utf-8"), self.source)

    def read(self, item: SourceItem) -> bytes:
        path = (self.root / item.uri).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ConnectorError(f"path escapes the corpus root: {item.uri}")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ConnectorError(f"cannot read {item.uri}: {exc}") from exc

    def unlisted_files(self) -> list[str]:
        """Files on disk that the manifest does not mention (and so are never indexed)."""
        listed = {item.uri for item in self.list_items()}
        found = {
            p.relative_to(self.root).as_posix()
            for p in self.root.rglob("*")
            if p.is_file() and p.name != MANIFEST_NAME
        }
        return sorted(found - listed)
