"""Chunking strategies: fixed, recursive, structure-aware and parent-child.

Sizes are counted in whitespace-separated words, not model tokens, so every strategy is compared
on the same unit. Phase 3 ablations vary these settings. With a 512-token embedder, the default
of 180 words leaves a wide margin.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from eka.documents import Block, ChunkDraft, ParsedDocument

ChunkStrategy = Literal["fixed", "recursive", "structure", "parent_child"]
STRATEGIES: tuple[ChunkStrategy, ...] = ("fixed", "recursive", "structure", "parent_child")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkConfig:
    strategy: ChunkStrategy = "recursive"
    max_words: int = 180
    overlap_words: int = 30
    parent_max_words: int = 600
    contextual_header: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown chunk strategy: {self.strategy!r}")
        if self.max_words < 20:
            raise ValueError("max_words must be at least 20")
        if not 0 <= self.overlap_words < self.max_words // 2:
            raise ValueError("overlap_words must be non-negative and below half of max_words")
        if self.parent_max_words < self.max_words:
            raise ValueError("parent_max_words must be at least max_words")

    @property
    def fingerprint(self) -> str:
        return (
            f"{self.strategy}:{self.max_words}:{self.overlap_words}:"
            f"{self.parent_max_words}:{int(self.contextual_header)}"
        )


def _words(text: str) -> int:
    return len(text.split())


def locator_for(blocks: list[Block], page_label: str | None) -> str:
    """Human-readable citation locator: page/slide range if known, else the heading path."""
    pages = [b.page for b in blocks if b.page is not None]
    if pages and page_label:
        lo, hi = min(pages), max(pages)
        return f"{page_label} {lo}" if lo == hi else f"{page_label}s {lo}-{hi}"
    first = next((b for b in blocks if b.heading_path), None)
    if first is not None:
        return " > ".join(first.heading_path)
    return "document"


def embed_text(draft: ChunkDraft, title: str, contextual_header: bool) -> str:
    """The text that is embedded. With a contextual header the title and headings lead it."""
    if not contextual_header:
        return draft.text
    trail = " > ".join(draft.heading_path)
    header = f"{title} | {trail}" if trail else title
    return f"{header}\n{draft.text}"


# ----------------------------------------------------------------------------- splitting


def _split_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def split_to_fit(text: str, max_words: int) -> list[str]:
    """Split one piece of text into pieces of at most ``max_words``: by sentence, then by word."""
    if _words(text) <= max_words:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in _SENTENCE_END.split(text):
        n = _words(sentence)
        if n > max_words:
            if current:
                pieces.append(" ".join(current))
                current, count = [], 0
            pieces.extend(_split_words(sentence, max_words))
            continue
        if count + n > max_words and current:
            pieces.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_table(text: str, max_words: int) -> list[str]:
    """Keep a table whole if it fits; otherwise split by rows, repeating the header row."""
    if _words(text) <= max_words:
        return [text]
    rows = text.split("\n")
    header, body = rows[0], rows[1:]
    out: list[str] = []
    current = [header]
    count = _words(header)
    for row in body:
        n = _words(row)
        if count + n > max_words and len(current) > 1:
            out.append("\n".join(current))
            current, count = [header], _words(header)
        current.append(row)
        count += n
    if len(current) > 1 or not out:
        out.append("\n".join(current))
    return out


@dataclass
class _Piece:
    text: str
    blocks: list[Block]
    kind: Literal["text", "table"] = "text"


def _block_pieces(blocks: list[Block], max_words: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    for block in blocks:
        if block.kind == "table":
            pieces.extend(_Piece(t, [block], "table") for t in split_table(block.text, max_words))
        else:
            pieces.extend(_Piece(t, [block]) for t in split_to_fit(block.text, max_words))
    return pieces


def _pack(pieces: list[_Piece], max_words: int) -> list[list[_Piece]]:
    """Greedily group consecutive text pieces up to ``max_words``. Tables stay on their own."""
    groups: list[list[_Piece]] = []
    current: list[_Piece] = []
    count = 0
    for piece in pieces:
        if piece.kind == "table":
            if current:
                groups.append(current)
                current, count = [], 0
            groups.append([piece])
            continue
        n = _words(piece.text)
        if current and count + n > max_words:
            groups.append(current)
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        groups.append(current)
    return groups


def _with_overlap(texts: list[str], kinds: Sequence[str], overlap: int) -> list[str]:
    if overlap <= 0:
        return texts
    out = [texts[0]] if texts else []
    for i in range(1, len(texts)):
        if kinds[i] == "table" or kinds[i - 1] == "table":
            out.append(texts[i])
            continue
        tail = " ".join(texts[i - 1].split()[-overlap:])
        out.append(f"{tail} {texts[i]}")
    return out


# ----------------------------------------------------------------------------- strategies


def _chunk_fixed(doc: ParsedDocument, cfg: ChunkConfig) -> list[ChunkDraft]:
    words: list[str] = []
    owner: list[int] = []
    for idx, block in enumerate(doc.blocks):
        for word in block.text.split():
            words.append(word)
            owner.append(idx)
    step = cfg.max_words - cfg.overlap_words
    drafts: list[ChunkDraft] = []
    for start in range(0, len(words), step):
        window = words[start : start + cfg.max_words]
        if not window:
            break
        covered = doc.blocks[owner[start] : owner[start + len(window) - 1] + 1]
        drafts.append(
            ChunkDraft(
                text=" ".join(window),
                locator=locator_for(covered, doc.page_label),
                heading_path=covered[0].heading_path,
                ordinal=len(drafts),
            )
        )
        if start + cfg.max_words >= len(words):
            break
    return drafts


def _drafts_from_groups(
    groups: list[list[_Piece]], doc: ParsedDocument, overlap: int, start_ordinal: int = 0
) -> list[ChunkDraft]:
    texts = ["\n\n".join(p.text for p in g) for g in groups]
    kinds = [g[0].kind for g in groups]
    texts = _with_overlap(texts, kinds, overlap)
    drafts: list[ChunkDraft] = []
    for i, (group, text) in enumerate(zip(groups, texts, strict=True)):
        blocks = [b for p in group for b in p.blocks]
        drafts.append(
            ChunkDraft(
                text=text,
                locator=locator_for(blocks, doc.page_label),
                heading_path=blocks[0].heading_path,
                ordinal=start_ordinal + i,
                kind=group[0].kind,
            )
        )
    return drafts


def _chunk_recursive(doc: ParsedDocument, cfg: ChunkConfig) -> list[ChunkDraft]:
    body_max = cfg.max_words - cfg.overlap_words
    pieces = _block_pieces(doc.blocks, body_max)
    return _drafts_from_groups(_pack(pieces, body_max), doc, cfg.overlap_words)


def _sections(doc: ParsedDocument) -> list[list[Block]]:
    """Group blocks into sections: by heading path, or by page when the document has no headings."""
    has_headings = any(b.kind == "heading" for b in doc.blocks)
    sections: list[list[Block]] = []
    key: object = object()
    for block in doc.blocks:
        new_key = block.heading_path if has_headings else block.page
        if block.kind == "heading" or new_key != key or not sections:
            sections.append([])
        key = new_key
        sections[-1].append(block)
    return sections


def _chunk_structure(doc: ParsedDocument, cfg: ChunkConfig, overlap: int) -> list[ChunkDraft]:
    body_max = cfg.max_words - overlap
    drafts: list[ChunkDraft] = []
    for section in _sections(doc):
        content = [b for b in section if b.kind != "heading"]
        if not content:
            continue
        pieces = _block_pieces(content, body_max)
        drafts.extend(
            _drafts_from_groups(_pack(pieces, body_max), doc, overlap, start_ordinal=len(drafts))
        )
    return drafts


def _chunk_parent_child(
    doc: ParsedDocument, cfg: ChunkConfig
) -> tuple[list[ChunkDraft], dict[str, str]]:
    children = _chunk_structure(doc, cfg, overlap=0)
    parents: dict[str, str] = {}
    out: list[ChunkDraft] = []
    group_index = 0
    words_in_group = 0
    group_texts: list[str] = []
    last_path: tuple[str, ...] | None = None
    for child in children:
        boundary = last_path is not None and child.heading_path != last_path
        if group_texts and (boundary or words_in_group + _words(child.text) > cfg.parent_max_words):
            parents[f"p{group_index}"] = "\n\n".join(group_texts)
            group_index += 1
            group_texts, words_in_group = [], 0
        group_texts.append(child.text)
        words_in_group += _words(child.text)
        last_path = child.heading_path
        out.append(child.model_copy(update={"parent_key": f"p{group_index}"}))
    if group_texts:
        parents[f"p{group_index}"] = "\n\n".join(group_texts)
    return out, parents


def chunk_document(
    doc: ParsedDocument, cfg: ChunkConfig
) -> tuple[list[ChunkDraft], dict[str, str]]:
    """Chunk a parsed document. Returns drafts and, for parent-child, ``{parent_key: text}``."""
    if cfg.strategy == "fixed":
        return _chunk_fixed(doc, cfg), {}
    if cfg.strategy == "recursive":
        return _chunk_recursive(doc, cfg), {}
    if cfg.strategy == "structure":
        return _chunk_structure(doc, cfg, cfg.overlap_words), {}
    return _chunk_parent_child(doc, cfg)
