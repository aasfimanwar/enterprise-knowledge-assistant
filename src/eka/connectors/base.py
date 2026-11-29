"""Connector contract: list documents with their ACLs, then read their bytes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from eka.documents import SourceItem


class ConnectorError(Exception):
    """A document could not be listed or read."""


class Connector(Protocol):
    """One source of documents. Every connector yields the same ``SourceItem`` model."""

    source: str

    def list_items(self) -> Iterator[SourceItem]: ...

    def read(self, item: SourceItem) -> bytes: ...
