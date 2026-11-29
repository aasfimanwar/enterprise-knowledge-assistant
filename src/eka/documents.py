"""Common document model shared by every connector, parser, chunker and store."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Sensitivity = Literal["public", "internal", "confidential", "restricted"]

#: Principal meaning "everyone", including users with no group memberships.
PUBLIC_PRINCIPAL = "*"


def sha256_hex(data: bytes) -> str:
    """Hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def make_doc_id(source: str, uri: str) -> str:
    """Stable document id derived from where the document lives, not from its content."""
    return hashlib.sha256(f"{source}\n{uri}".encode()).hexdigest()[:16]


class SourceItem(BaseModel):
    """What a connector lists for one document: location, ACL and authoring metadata.

    The ACL is mandatory and non-empty: a document with no ACL is never indexed (deny by default).
    ``"*"`` means everyone. Principals look like ``user:alice`` or ``group:finance``.
    """

    model_config = ConfigDict(frozen=True)

    source: str
    uri: str
    title: str
    doc_type: str
    last_modified: datetime
    acl: tuple[str, ...] = Field(min_length=1)
    department: str
    sensitivity: Sensitivity
    series_id: str | None = None
    version: str | None = None
    effective_date: date | None = None
    valid_until: date | None = None
    region: str | None = None

    @property
    def doc_id(self) -> str:
        return make_doc_id(self.source, self.uri)


BlockKind = Literal["heading", "text", "table"]


class Block(BaseModel):
    """One structural unit of a parsed document."""

    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    text: str
    level: int = 0
    heading_path: tuple[str, ...] = ()
    page: int | None = None


class ParsedDocument(BaseModel):
    """Parser output: ordered blocks plus how page numbers should be labelled."""

    title: str | None = None
    blocks: list[Block]
    page_label: Literal["page", "slide"] | None = None


class ChunkDraft(BaseModel):
    """A chunk before it is bound to a document, embedded or stored."""

    model_config = ConfigDict(frozen=True)

    text: str
    locator: str
    heading_path: tuple[str, ...] = ()
    ordinal: int
    parent_key: str | None = None
    kind: Literal["text", "table"] = "text"


class ParseError(Exception):
    """Raised when a document cannot be parsed; the pipeline sends it to the dead-letter queue."""
