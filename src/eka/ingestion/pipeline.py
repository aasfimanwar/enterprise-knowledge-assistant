"""Ingestion pipeline: read, parse, chunk, embed, upsert, with incremental sync.

Behaviour that matters for correctness:
- Change detection uses a content hash plus a hash of metadata/ACL/config, so an ACL change with
  unchanged content still re-writes the chunk payloads.
- New chunks are upserted before stale ones are deleted. Writes are idempotent (stable chunk ids).
- A document that fails at any stage goes to the dead-letter queue; its previously indexed chunks
  are left alone and the run continues.
- Documents that disappear from the source are tombstoned and their chunks deleted. A document with
  no valid manifest entry therefore stops being served (fail closed).
- Within a (series, region) the newest document is current; older ones stay indexed but flagged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from eka.connectors.base import Connector, ConnectorError
from eka.documents import ParsedDocument, ParseError, SourceItem, sha256_hex
from eka.embedding.base import Embedder
from eka.ingestion.chunking import ChunkConfig, chunk_document, embed_text
from eka.ingestion.parsers import parse_document
from eka.ingestion.state import StateDb, utcnow
from eka.security.sanitize import Sanitiser
from eka.vectorstore.base import IndexSpec, VectorRecord, VectorStore

log = logging.getLogger(__name__)

#: Bump when the stored payload shape changes, to force a re-index.
# 2: the keyword (FTS5) index was added; changing it re-indexes every document once.
INGEST_SCHEMA_VERSION = 2
#: The libraries whose output becomes indexed text. Upgrading one can change what is extracted
#: from a file whose bytes have not changed, so their versions are part of the change fingerprint.
PARSER_LIBRARIES = ("pypdf", "defusedxml")


def parser_fingerprint() -> str:
    from importlib.metadata import PackageNotFoundError, version

    parts = []
    for name in PARSER_LIBRARIES:
        try:
            parts.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            parts.append(f"{name}==unknown")
    return ",".join(parts)


EMBED_BATCH = 64
NEAR_DUPLICATE_MAX_DISTANCE = 3


def simhash(text: str) -> int:
    """64-bit SimHash over word 3-shingles. Small Hamming distance means near-identical text."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    shingles = [" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))]
    votes = [0] * 64
    for shingle in shingles:
        h = int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            votes[bit] += 1 if (h >> bit) & 1 else -1
    return sum(1 << bit for bit in range(64) if votes[bit] > 0)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def make_chunk_id(doc_id: str, fingerprint: str, ordinal: int, text: str) -> str:
    digest = hashlib.sha256(
        f"{doc_id}|{fingerprint}|{ordinal}|{sha256_hex(text.encode())}".encode()
    )
    return digest.hexdigest()[:32]


def make_parent_id(doc_id: str, key: str, text: str) -> str:
    return hashlib.sha256(f"{doc_id}|{key}|{sha256_hex(text.encode())}".encode()).hexdigest()[:32]


def _meta_hash(
    item: SourceItem, cfg: ChunkConfig, embedder_model: str, sanitiser_fingerprint: str = ""
) -> str:
    data = item.model_dump(mode="json", exclude={"last_modified"})
    data["acl"] = sorted(item.acl)
    data["_chunking"] = cfg.fingerprint
    data["_embedder"] = embedder_model
    data["_schema"] = INGEST_SCHEMA_VERSION
    data["_parsers"] = parser_fingerprint()
    if sanitiser_fingerprint:  # absent, so that an unsanitised index keeps its old hashes
        data["_sanitiser"] = sanitiser_fingerprint
    return sha256_hex(json.dumps(data, sort_keys=True).encode())


@dataclass
class IngestReport:
    run_id: str
    seen: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    failed: int = 0
    superseded_changes: int = 0
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    failures: list[tuple[str, str, str]] = field(default_factory=list)
    near_duplicates: list[tuple[str, str, int]] = field(default_factory=list)
    #: What the sanitiser changed in documents indexed in this run (not the unchanged ones).
    redactions: Counter[str] = field(default_factory=Counter)
    injections: Counter[str] = field(default_factory=Counter)
    invisible_removed: int = 0
    sanitised_documents: list[str] = field(default_factory=list)


class IngestPipeline:
    def __init__(
        self,
        connector: Connector,
        store: VectorStore,
        embedder: Embedder,
        state: StateDb,
        chunk_config: ChunkConfig | None = None,
        sanitiser: Sanitiser | None = None,
    ) -> None:
        self.connector = connector
        self.store = store
        self.embedder = embedder
        self.state = state
        self.cfg = chunk_config or ChunkConfig()
        self.sanitiser = sanitiser

    # ------------------------------------------------------------------ public

    def run(self) -> IngestReport:
        run_id = hashlib.sha256(utcnow().isoformat().encode()).hexdigest()[:12]
        report = IngestReport(run_id=run_id)
        self.store.ensure_index(
            IndexSpec(self.embedder.model_name, self.embedder.runtime, self.embedder.dim)
        )
        self.state.start_run(run_id)
        items = list(self.connector.list_items())
        seen: set[str] = set()
        for item in items:
            seen.add(item.doc_id)
            report.seen += 1
            self._sync_item(item, report)
        self._tombstone_missing(seen, report)
        self._recompute_currentness(report)
        self._refresh_near_duplicates(report)
        self.state.finish_run(run_id, {k: v for k, v in report.__dict__.items() if k != "failures"})
        return report

    # ------------------------------------------------------------------ per document

    def _sync_item(self, item: SourceItem, report: IngestReport) -> None:
        doc_id = item.doc_id
        try:
            data = self.connector.read(item)
        except ConnectorError as exc:
            self._fail(item, "read", str(exc), report)
            return
        content_hash = sha256_hex(data)
        meta_hash = _meta_hash(
            item,
            self.cfg,
            self.embedder.model_name,
            self.sanitiser.fingerprint if self.sanitiser else "",
        )
        prev = self.state.get_doc(doc_id)
        if (
            prev is not None
            and prev.status == "active"
            and prev.content_hash == content_hash
            and prev.meta_hash == meta_hash
        ):
            report.unchanged += 1
            return
        try:
            parsed = parse_document(data, item.doc_type)
        except ParseError as exc:
            self._fail(item, "parse", str(exc), report)
            return
        if self.sanitiser is not None:
            parsed, found = self.sanitiser.document(parsed, item.uri)
            if found.changed:
                report.redactions.update(found.redactions)
                report.injections.update(found.injections)
                report.invisible_removed += found.invisible_removed
                report.sanitised_documents.append(item.uri)
        try:
            self._index_document(item, parsed, content_hash, meta_hash, prev, report)
        except Exception as exc:  # noqa: BLE001  one bad document must not stop the run
            log.exception("indexing failed for %s", item.uri)
            self._fail(item, "index", f"{type(exc).__name__}: {exc}", report)
            return
        self.state.clear_failures(item.source, item.uri)
        if prev is None or prev.status != "active":
            report.added += 1
        else:
            report.updated += 1

    def _fail(self, item: SourceItem, stage: str, error: str, report: IngestReport) -> None:
        log.warning("dead-lettering %s at %s: %s", item.uri, stage, error)
        self.state.record_failure(item.source, item.uri, stage, error)
        report.failed += 1
        report.failures.append((item.uri, stage, error))

    def _index_document(
        self,
        item: SourceItem,
        parsed: ParsedDocument,
        content_hash: str,
        meta_hash: str,
        prev: Any,
        report: IngestReport,
    ) -> None:
        doc_id = item.doc_id
        title = item.title or parsed.title or item.uri
        drafts, parent_texts = chunk_document(parsed, self.cfg)
        if not drafts:
            raise ParseError("document produced no text")
        texts = [embed_text(d, title, self.cfg.contextual_header) for d in drafts]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            vectors.extend(self.embedder.embed_documents(texts[start : start + EMBED_BATCH]))

        parent_ids = {key: make_parent_id(doc_id, key, text) for key, text in parent_texts.items()}
        parent_locator: dict[str, str] = {}
        for d in drafts:
            if d.parent_key and d.parent_key not in parent_locator:
                parent_locator[d.parent_key] = d.locator

        is_current = True if prev is None else prev.is_current
        superseded_by = None if prev is None else prev.superseded_by
        records: list[VectorRecord] = []
        for draft, vector in zip(drafts, vectors, strict=True):
            chunk_id = make_chunk_id(doc_id, self.cfg.fingerprint, draft.ordinal, draft.text)
            records.append(
                VectorRecord(
                    id=chunk_id,
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "source": item.source,
                        "uri": item.uri,
                        "title": title,
                        "doc_type": item.doc_type,
                        "department": item.department,
                        "sensitivity": item.sensitivity,
                        "version": item.version,
                        "series_id": item.series_id,
                        "region": item.region,
                        "effective_date": item.effective_date.isoformat()
                        if item.effective_date
                        else None,
                        "valid_until": item.valid_until.isoformat() if item.valid_until else None,
                        "locator": draft.locator,
                        "heading_path": list(draft.heading_path),
                        "text": draft.text,
                        "ordinal": draft.ordinal,
                        "chunk_kind": draft.kind,
                        "acl_principals": list(item.acl),
                        "is_current": is_current,
                        "superseded_by": superseded_by,
                        "parent_id": parent_ids.get(draft.parent_key) if draft.parent_key else None,
                        "chunk_strategy": self.cfg.fingerprint,
                        "embedder_model": self.embedder.model_name,
                        "ingest_run_id": report.run_id,
                    },
                )
            )
        old_ids = self.state.chunk_ids(doc_id)
        new_ids = [r.id for r in records]
        self.store.upsert(records)
        stale = [i for i in old_ids if i not in set(new_ids)]
        self.store.delete(stale)
        report.chunks_upserted += len(records)
        report.chunks_deleted += len(stale)

        normalised = " ".join(b.text for b in parsed.blocks)
        with self.state.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
            self.state.keyword_replace(
                conn,
                doc_id,
                [
                    (r.id, title, str(r.payload["text"]), json.dumps(r.payload, sort_keys=True))
                    for r in records
                ],
            )
            conn.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, ordinal) VALUES (?, ?, ?)",
                [(r.id, doc_id, i) for i, r in enumerate(records)],
            )
            conn.executemany(
                "INSERT INTO parents (parent_id, doc_id, text, locator) VALUES (?, ?, ?, ?)",
                [
                    (parent_ids[k], doc_id, text, parent_locator.get(k, "document"))
                    for k, text in parent_texts.items()
                ],
            )
            conn.execute(
                "INSERT OR REPLACE INTO documents (doc_id, source, uri, title, doc_type, "
                "content_hash, meta_hash, version, series_id, region, effective_date, valid_until, "
                "department, sensitivity, acl_json, last_modified, simhash, status, is_current, "
                "superseded_by, chunk_strategy, chunk_count, last_synced) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "'active', ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    item.source,
                    item.uri,
                    title,
                    item.doc_type,
                    content_hash,
                    meta_hash,
                    item.version,
                    item.series_id,
                    item.region,
                    item.effective_date.isoformat() if item.effective_date else None,
                    item.valid_until.isoformat() if item.valid_until else None,
                    item.department,
                    item.sensitivity,
                    json.dumps(sorted(item.acl)),
                    item.last_modified.isoformat(),
                    f"{simhash(normalised):016x}",
                    int(is_current),
                    superseded_by,
                    self.cfg.fingerprint,
                    len(records),
                    utcnow().isoformat(),
                ),
            )

    # ------------------------------------------------------------------ after the loop

    def _tombstone_missing(self, seen: set[str], report: IngestReport) -> None:
        for doc_id in sorted(self.state.active_doc_ids(self.connector.source) - seen):
            ids = self.state.chunk_ids(doc_id)
            self.store.delete(ids)
            with self.state.transaction() as conn:
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
                self.state.keyword_delete_doc(conn, doc_id)
                conn.execute(
                    "UPDATE documents SET status = 'deleted', chunk_count = 0, last_synced = ? "
                    "WHERE doc_id = ?",
                    (utcnow().isoformat(), doc_id),
                )
            report.deleted += 1
            report.chunks_deleted += len(ids)

    def _recompute_currentness(self, report: IngestReport) -> None:
        """Newest document in each (series, region) is current; the rest are superseded."""
        groups: dict[tuple[str, str], list[Any]] = {}
        for row in self.state.series_members():
            groups.setdefault((row["series_id"], row["region"] or ""), []).append(row)
        for members in groups.values():
            newest = max(
                members,
                key=lambda r: (r["effective_date"] or r["last_modified"][:10], r["last_modified"]),
            )
            for row in members:
                should_be_current = row["doc_id"] == newest["doc_id"]
                target = None if should_be_current else newest["doc_id"]
                if bool(row["is_current"]) == should_be_current and row["superseded_by"] == target:
                    continue
                self.store.set_current(
                    self.state.chunk_ids(row["doc_id"]), should_be_current, target
                )
                with self.state.transaction() as conn:
                    conn.execute(
                        "UPDATE documents SET is_current = ?, superseded_by = ? WHERE doc_id = ?",
                        (int(should_be_current), target, row["doc_id"]),
                    )
                report.superseded_changes += 1

    def _refresh_near_duplicates(self, report: IngestReport) -> None:
        """Record near-duplicate pairs for provenance. Nothing is dropped from the index here:
        ACLs can differ between copies, so de-duplication happens at query time (Phase 3)."""
        pairs = []
        for (a, ha), (b, hb) in combinations(sorted(self.state.simhashes()), 2):
            distance = hamming(ha, hb)
            if distance <= NEAR_DUPLICATE_MAX_DISTANCE:
                pairs.append((a, b, distance))
        with self.state.transaction() as conn:
            conn.execute("DELETE FROM near_duplicates")
            conn.executemany("INSERT INTO near_duplicates VALUES (?, ?, ?)", pairs)
        report.near_duplicates = pairs
