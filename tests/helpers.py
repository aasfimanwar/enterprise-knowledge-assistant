"""Shared test helpers: tiny corpora written to disk and ready-made pipeline parts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from eka.connectors.base import Connector
from eka.connectors.local_files import LocalFilesConnector
from eka.corpus import writers as w
from eka.embedding.hashing import HashingEmbedder
from eka.ingestion.chunking import ChunkConfig
from eka.ingestion.pipeline import IngestPipeline, IngestReport
from eka.ingestion.state import StateDb
from eka.security.sanitize import Sanitiser
from eka.vectorstore.qdrant_local import QdrantLocalStore


@dataclass
class Doc:
    path: str
    items: list[w.Item]
    title: str = "Doc"
    acl: list[str] = field(default_factory=lambda: ["group:all-staff"])
    department: str = "hr"
    sensitivity: str = "internal"
    series_id: str | None = None
    version: str | None = None
    effective_date: str | None = None
    region: str | None = None
    extra: dict[str, object] = field(default_factory=dict)
    raw: bytes | None = None


def write_corpus(root: Path, docs: list[Doc]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for d in docs:
        fmt = d.path.rsplit(".", 1)[1]
        data = d.raw if d.raw is not None else w.render(fmt, d.items)
        target = root / d.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        entry: dict[str, object] = {
            "path": d.path,
            "title": d.title,
            "department": d.department,
            "sensitivity": d.sensitivity,
            "acl": d.acl,
            "last_modified": "2025-03-01T09:00:00+00:00",
        }
        for key in ("series_id", "version", "effective_date", "region"):
            value = getattr(d, key)
            if value:
                entry[key] = value
        entry.update(d.extra)
        lines.append(json.dumps(entry))
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def text_doc(path: str, body: str, **kwargs: object) -> Doc:
    return Doc(path=path, items=[w.title(kwargs.pop("title", "Doc")), w.p(body)], **kwargs)  # type: ignore[arg-type]


class Stack:
    """A throwaway in-memory pipeline: hashing embedder, in-memory store and state."""

    def __init__(
        self,
        root: Path,
        source: str = "test",
        cfg: ChunkConfig | None = None,
        store: QdrantLocalStore | None = None,
        state: StateDb | None = None,
        embedder: HashingEmbedder | None = None,
    ) -> None:
        self.root = root
        self.source = source
        self.embedder = embedder or HashingEmbedder()
        self.store = store or QdrantLocalStore(None)
        self.state = state or StateDb(None)
        self.cfg = cfg or ChunkConfig()

    def run(
        self, connector: Connector | None = None, sanitiser: Sanitiser | None = None
    ) -> IngestReport:
        connector = connector or LocalFilesConnector(self.root, source=self.source)
        return IngestPipeline(
            connector, self.store, self.embedder, self.state, self.cfg, sanitiser=sanitiser
        ).run()

    def close(self) -> None:
        self.store.close()
        self.state.close()
