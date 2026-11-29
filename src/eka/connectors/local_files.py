"""Local-files connector. ACLs and authoring metadata come from ``manifest.jsonl``.

Files that are not listed in the manifest are never indexed: no ACL means no access.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

from eka.connectors.base import ConnectorError
from eka.documents import SourceItem

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.jsonl"


def _opt_date(value: Any) -> date | None:
    return date.fromisoformat(value) if value else None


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
        with manifest.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    yield SourceItem(
                        source=self.source,
                        uri=entry["path"],
                        title=entry["title"],
                        doc_type=Path(entry["path"]).suffix.lstrip(".").lower(),
                        last_modified=datetime.fromisoformat(entry["last_modified"]),
                        acl=tuple(entry["acl"]),
                        department=entry["department"],
                        sensitivity=entry["sensitivity"],
                        series_id=entry.get("series_id"),
                        version=entry.get("version"),
                        effective_date=_opt_date(entry.get("effective_date")),
                        valid_until=_opt_date(entry.get("valid_until")),
                        region=entry.get("region"),
                    )
                except (KeyError, ValueError) as exc:
                    log.warning("skipping manifest line %d: %s", line_no, exc)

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
