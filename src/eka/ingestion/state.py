"""SQLite state: per-document sync state, chunk ids, parents, dead-letter queue, run history."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
CREATE TABLE IF NOT EXISTS chunk_payloads (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_payloads_doc ON chunk_payloads(doc_id);
CREATE TABLE IF NOT EXISTS sync_runs (
  run_id TEXT PRIMARY KEY,
  started TEXT NOT NULL,
  finished TEXT,
  report_json TEXT
);
"""


FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, title, chunk_id UNINDEXED, doc_id UNINDEXED, tokenize = 'porter unicode61'
);
"""


class KeywordIndexUnavailableError(Exception):
    """This SQLite build has no FTS5, so keyword search cannot run."""


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: str
    score: float
    payload: dict[str, Any]
    acl: tuple[str, ...]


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
        # The API serves from worker threads; every caller serialises access with its own lock.
        self._conn = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self.keyword_enabled = True
        try:
            self._conn.executescript(FTS_SCHEMA)
        except sqlite3.OperationalError:
            self.keyword_enabled = False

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

    def chunk_payload(self, chunk_id: str) -> dict[str, Any] | None:
        """The stored payload of one chunk of an active document, with its currency as it is now.
        Used when a vector store returns ids and filter fields only (ADR-023)."""
        row = self._conn.execute(
            "SELECT p.payload_json AS payload, d.is_current AS is_current "
            "FROM chunk_payloads p JOIN documents d ON d.doc_id = p.doc_id "
            "WHERE p.chunk_id = ? AND d.status = 'active'",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        payload: dict[str, Any] = json.loads(row["payload"])
        payload["is_current"] = bool(row["is_current"])
        return payload

    def index_version(self) -> str:
        """Changes whenever any document, its access list or its currency changes."""
        digest = hashlib.sha256()
        for row in self._conn.execute(
            "SELECT doc_id, content_hash, meta_hash, is_current, status FROM documents "
            "ORDER BY doc_id"
        ):
            digest.update("|".join(str(v) for v in row).encode("utf-8") + b"\n")
        return digest.hexdigest()[:16]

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
            "keyword_chunks": self.keyword_count(),
        }

    def get_parent(self, parent_id: str) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT text, locator FROM parents WHERE parent_id = ?", (parent_id,)
        ).fetchone()
        return (row["text"], row["locator"]) if row else None

    # ---- keyword index (FTS5, ADR-003) ----------------------------------------------

    def keyword_replace(
        self, conn: sqlite3.Connection, doc_id: str, rows: list[tuple[str, str, str, str]]
    ) -> None:
        """Replace one document's keyword rows. ``rows`` are (chunk_id, title, text, payload_json).
        Call inside the same transaction that rewrites the document's chunks."""
        self.keyword_delete_doc(conn, doc_id)
        conn.executemany(
            "INSERT INTO chunk_payloads (chunk_id, doc_id, payload_json) VALUES (?, ?, ?)",
            [(cid, doc_id, payload) for cid, _t, _x, payload in rows],
        )
        if self.keyword_enabled:
            conn.executemany(
                "INSERT INTO chunks_fts (text, title, chunk_id, doc_id) VALUES (?, ?, ?, ?)",
                [(text, title, cid, doc_id) for cid, title, text, _p in rows],
            )

    def keyword_delete_doc(self, conn: sqlite3.Connection, doc_id: str) -> None:
        conn.execute("DELETE FROM chunk_payloads WHERE doc_id = ?", (doc_id,))
        if self.keyword_enabled:
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))

    def keyword_count(self) -> int:
        if not self.keyword_enabled:
            return 0
        return int(self._conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])

    def keyword_search(
        self,
        match: str,
        principals: frozenset[str],
        limit: int,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> list[KeywordHit]:
        """BM25 over chunks. Access, currency and department predicates are in the same SQL
        statement as the match, so they apply before ranking and limiting."""
        if not self.keyword_enabled:
            raise KeywordIndexUnavailableError("this SQLite build has no FTS5")
        if not match or not principals:
            return []
        marks = ",".join("?" for _ in principals)
        # Only "?" placeholders are interpolated; every value travels as a bound parameter.
        sql = (
            "SELECT chunk_payloads.chunk_id AS chunk_id, chunk_payloads.payload_json AS payload, "  # noqa: S608
            "documents.acl_json AS acl, documents.is_current AS is_current, "
            "bm25(chunks_fts) AS rank "
            "FROM chunks_fts "
            "JOIN documents ON documents.doc_id = chunks_fts.doc_id "
            "JOIN chunk_payloads ON chunk_payloads.chunk_id = chunks_fts.chunk_id "
            "WHERE chunks_fts MATCH ? AND documents.status = 'active' "
            f"AND EXISTS (SELECT 1 FROM json_each(documents.acl_json) WHERE value IN ({marks}))"
        )
        params: list[Any] = [match, *sorted(principals)]
        if current_only:
            sql += " AND documents.is_current = 1"
        if departments:
            sql += f" AND documents.department IN ({','.join('?' for _ in departments)})"
            params.extend(departments)
        sql += " ORDER BY rank, chunk_payloads.chunk_id LIMIT ?"
        params.append(limit)
        hits: list[KeywordHit] = []
        for row in self._conn.execute(sql, params):
            payload: dict[str, Any] = json.loads(row["payload"])
            payload["is_current"] = bool(row["is_current"])
            # FTS5 bm25() is lower-is-better and negative; flip it so bigger means closer.
            hits.append(
                KeywordHit(
                    row["chunk_id"], -float(row["rank"]), payload, tuple(json.loads(row["acl"]))
                )
            )
        return hits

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
