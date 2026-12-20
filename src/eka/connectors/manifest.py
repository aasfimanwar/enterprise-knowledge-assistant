"""Reading ``manifest.jsonl``: the ACL and authoring metadata that a share cannot carry itself.

Rules, all of them deny-by-default:
- a line that does not parse, or lacks a required field, is skipped (and logged);
- a path that is absolute, contains ``..`` or a backslash is skipped;
- a path that appears twice is dropped entirely, because two answers is no answer.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from eka.documents import SourceItem

log = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.jsonl"


def _opt_date(value: Any) -> date | None:
    return date.fromisoformat(value) if value else None


def safe_relative_path(path: str) -> bool:
    """A path a connector may join onto its root without leaving it."""
    if not path or "\\" in path or "\x00" in path:
        return False
    pure = PurePosixPath(path)
    # Only the one spelling of each path: "./a", "a//b" and "a/" would be second names for a file.
    return not pure.is_absolute() and ".." not in pure.parts and pure.as_posix() == path


def parse_manifest(text: str, source: str) -> list[SourceItem]:
    items: dict[str, SourceItem] = {}
    duplicated: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            path = entry["path"]
            if not safe_relative_path(path):
                raise ValueError(f"unsafe path {path!r}")
            item = SourceItem(
                source=source,
                uri=path,
                title=entry["title"],
                doc_type=Path(path).suffix.lstrip(".").lower(),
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
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("skipping manifest line %d: %s", line_no, exc)
            continue
        if path in items:
            duplicated.add(path)
        items[path] = item
    for path in sorted(duplicated):
        log.warning("manifest lists %s more than once; it is not indexed", path)
        del items[path]
    return list(items.values())
