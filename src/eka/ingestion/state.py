"""SQLite state: per-document sync state, chunk ids, parents, dead-letter queue, run history."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  uri TEXT NOT NULL,
  title TEXT NOT NULL,
  doc_type TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  meta_hash TEXT NOT NULL,
  version TEXT,
  series_id TEXT,
  region TEXT,
  effective_date TEXT,
  valid_until TEXT,
  department TEXT NOT NULL,
  sensitivity TEXT NOT NULL,
  acl_json TEXT NOT NULL,
  last_modified TEXT NOT NULL,
  simhash TEXT,
  status TEXT NOT NULL,
  is_current INTEGER NOT NULL DEFAULT 1,
  superseded_by TEXT,
  chunk_strategy TEXT,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  last_synced TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  ordinal INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS parents (
  parent_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  text TEXT NOT NULL,
  locator TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_parents_doc ON parents(doc_id);
CREATE TABLE IF NOT EXISTS dlq (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT NOT NULL,
  uri TEXT NOT NULL,
  stage TEXT NOT NULL,
  error TEXT NOT NULL,
  attempts INTEGER NOT NULL,
  first_seen TEXT NOT NULL,
  last_seen TEXT NOT NULL,
  UNIQUE (source, uri, stage)
);
CREATE TABLE IF NOT EXISTS near_duplicates (
  doc_a TEXT NOT NULL,
  doc_b TEXT NOT NULL,
  distance INTEGER NOT NULL,
  PRIMARY KEY (doc_a, doc_b)
);
CREATE TABLE IF NOT EXISTS sync_runs (
  run_id TEXT PRIMARY KEY,
  started TEXT NOT NULL,
  finished TEXT,
  report_json TEXT
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class DocState:
    doc_id: str
    content_hash: str
    meta_hash: str
    status: str
    is_current: bool
    superseded_by: str | None
    acl: tuple[str, ...]
    chunk_strategy: str | None


class StateDb:
    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path) if path else ":memory:")
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ---- documents ------------------------------------------------------------------

    def get_doc(self, doc_id: str) -> DocState | None:
        row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        return DocState(
            doc_id=row["doc_id"],
            content_hash=row["content_hash"],
            meta_hash=row["meta_hash"],
            status=row["status"],
            is_current=bool(row["is_current"]),
            superseded_by=row["superseded_by"],
            acl=tuple(json.loads(row["acl_json"])),
            chunk_strategy=row["chunk_strategy"],
        )

    def active_doc_ids(self, source: str | None = None) -> set[str]:
        """Active documents, optionally only those from one source."""
        if source is None:
            rows = self._conn.execute("SELECT doc_id FROM documents WHERE status = 'active'")
        else:
            rows = self._conn.execute(
                "SELECT doc_id FROM documents WHERE status = 'active' AND source = ?", (source,)
            )
        return {r["doc_id"] for r in rows}

    def chunk_ids(self, doc_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id = ? ORDER BY ordinal", (doc_id,)
        )
        return [r["chunk_id"] for r in rows]

    def acl_for(self, doc_id: str) -> tuple[str, ...] | None:
        """Source-of-truth ACL used for the final access check at query time."""
        row = self._conn.execute(
            "SELECT acl_json FROM documents WHERE doc_id = ? AND status = 'active'", (doc_id,)
        ).fetchone()
        return tuple(json.loads(row["acl_json"])) if row else None

    def series_members(self) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                "SELECT doc_id, series_id, region, effective_date, last_modified, is_current, "
                "superseded_by FROM documents WHERE status = 'active' AND series_id IS NOT NULL"
            )
        )

    def simhashes(self) -> list[tuple[str, int]]:
        rows = self._conn.execute(
            "SELECT doc_id, simhash FROM documents WHERE status = 'active' AND simhash IS NOT NULL"
        )
        return [(r["doc_id"], int(r["simhash"], 16)) for r in rows]

    def title_and_uri(self, doc_id: str) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT title, uri FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return (row["title"], row["uri"]) if row else None

    def counts(self) -> dict[str, int]:
        def one(sql: str) -> int:
            return int(self._conn.execute(sql).fetchone()[0])

        return {
            "documents_active": one("SELECT COUNT(*) FROM documents WHERE status = 'active'"),
            "documents_deleted": one("SELECT COUNT(*) FROM documents WHERE status = 'deleted'"),
            "documents_superseded": one(
                "SELECT COUNT(*) FROM documents WHERE status = 'active' AND is_current = 0"
            ),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "parents": one("SELECT COUNT(*) FROM parents"),
            "dlq": one("SELECT COUNT(*) FROM dlq"),
            "near_duplicate_pairs": one("SELECT COUNT(*) FROM near_duplicates"),
        }

    def get_parent(self, parent_id: str) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT text, locator FROM parents WHERE parent_id = ?", (parent_id,)
        ).fetchone()
        return (row["text"], row["locator"]) if row else None

    # ---- dead-letter queue ----------------------------------------------------------

    def record_failure(self, source: str, uri: str, stage: str, error: str) -> None:
        now = utcnow().isoformat()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO dlq (source, uri, stage, error, attempts, first_seen, last_seen) "
                "VALUES (?, ?, ?, ?, 1, ?, ?) "
                "ON CONFLICT(source, uri, stage) DO UPDATE SET "
                "error = excluded.error, attempts = attempts + 1, last_seen = excluded.last_seen",
                (source, uri, stage, error[:2000], now, now),
            )

    def clear_failures(self, source: str, uri: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM dlq WHERE source = ? AND uri = ?", (source, uri))

    def failures(self) -> list[sqlite3.Row]:
        return list(self._conn.execute("SELECT * FROM dlq ORDER BY id"))

    # ---- runs -----------------------------------------------------------------------

    def start_run(self, run_id: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO sync_runs (run_id, started) VALUES (?, ?)",
                (run_id, utcnow().isoformat()),
            )

    def finish_run(self, run_id: str, report: dict[str, object]) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE sync_runs SET finished = ?, report_json = ? WHERE run_id = ?",
                (utcnow().isoformat(), json.dumps(report, default=str), run_id),
            )
