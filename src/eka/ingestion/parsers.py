"""Parsers for PDF, DOCX, PPTX, Markdown, HTML and plain text.

DOCX and PPTX are read with the standard library (zip + defusedxml) so the project needs no
native XML dependency. Known limits: DOCX headers/footers, comments and tracked-change history are
not read; PPTX charts and images are ignored. Hidden content is not indexed: DOCX runs marked
hidden, HTML elements marked hidden, and Markdown/HTML comments are skipped. PPTX speaker notes
*are* indexed.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable
from html.parser import HTMLParser
from xml.etree.ElementTree import Element  # noqa: S405  (type only; parsing uses defusedxml)

from defusedxml import ElementTree as SafeET  # type: ignore[import-untyped]
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from eka.documents import Block, BlockKind, ParsedDocument, ParseError
from eka.ingestion.clean import (
    dehyphenate,
    normalise_space,
    split_paragraphs,
    strip_repeated_lines,
)

MAX_MEMBER_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 2000

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class _HeadingTracker:
    """Keeps the current heading path while blocks are appended in reading order."""

    def __init__(self) -> None:
        self.path: list[tuple[int, str]] = []
        self.blocks: list[Block] = []

    def _current(self) -> tuple[str, ...]:
        return tuple(text for _, text in self.path)

    def heading(self, level: int, text: str, page: int | None = None) -> None:
        text = text.strip()
        if not text:
            return
        while self.path and self.path[-1][0] >= level:
            self.path.pop()
        self.path.append((level, text))
        self.blocks.append(
            Block(kind="heading", text=text, level=level, heading_path=self._current(), page=page)
        )

    def add(self, kind: BlockKind, text: str, page: int | None = None) -> None:
        text = text.strip()
        if text:
            self.blocks.append(Block(kind=kind, text=text, heading_path=self._current(), page=page))


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


# --------------------------------------------------------------------------- plain text


def parse_text(content: bytes) -> ParsedDocument:
    text = normalise_space(_decode(content))
    tracker = _HeadingTracker()
    for para in split_paragraphs(text):
        tracker.add("text", para)
    return ParsedDocument(title=None, blocks=tracker.blocks)


# --------------------------------------------------------------------------- markdown

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _md_table_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return " | ".join(cells)


def parse_markdown(content: bytes) -> ParsedDocument:
    text = _MD_COMMENT.sub("", _decode(content)).replace("\r\n", "\n")
    tracker = _HeadingTracker()
    title: str | None = None
    paragraph: list[str] = []
    table: list[str] = []
    in_fence = False

    def flush_paragraph() -> None:
        if paragraph:
            tracker.add("text", " ".join(paragraph) if not in_fence else "\n".join(paragraph))
            paragraph.clear()

    def flush_table() -> None:
        if table:
            tracker.add("table", "\n".join(table))
            table.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            flush_table()
            in_fence = not in_fence
            continue
        if in_fence:
            paragraph.append(line)
            continue
        heading = _MD_HEADING.match(stripped)
        if heading:
            flush_paragraph()
            flush_table()
            level = len(heading.group(1))
            tracker.heading(level, heading.group(2))
            if title is None and level == 1:
                title = heading.group(2).strip()
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            if not _MD_SEPARATOR.match(stripped):
                table.append(_md_table_row(stripped))
            continue
        flush_table()
        if not stripped:
            flush_paragraph()
        else:
            paragraph.append(stripped)
    flush_paragraph()
    flush_table()
    return ParsedDocument(title=title, blocks=tracker.blocks)


# --------------------------------------------------------------------------- html

_BLOCK_TAGS = {"p", "li", "pre", "blockquote", "figcaption", "dd", "dt"}
_SKIP_TAGS = {"script", "style", "noscript", "template", "head", "nav"}
_VOID = {"br", "hr", "img", "input", "meta", "link", "source", "wbr"}


class _HtmlCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tracker = _HeadingTracker()
        self.title: str | None = None
        self._skip_depth = 0
        self._hidden_stack: list[str] = []
        self._buffer: list[str] = []
        self._current_tag: str | None = None
        self._in_title = False
        self._table: list[list[str]] | None = None
        self._cell: list[str] | None = None
        self._row: list[str] | None = None

    @staticmethod
    def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
        d = {k: (v or "") for k, v in attrs}
        style = d.get("style", "").replace(" ", "").lower()
        return (
            "hidden" in d
            or "display:none" in style
            or "visibility:hidden" in style
            or d.get("aria-hidden") == "true"
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br" and self._buffer:
                self._buffer.append(" ")
            return
        if self._hidden_stack or self._is_hidden(attrs):
            self._hidden_stack.append(tag)
            return
        if tag == "title":
            self._in_title = True
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            self._flush()
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []
        elif re.fullmatch(r"h[1-6]", tag) or tag in _BLOCK_TAGS:
            self._flush()
            self._current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID:
            return
        if self._hidden_stack:
            if tag == self._hidden_stack[-1]:
                self._hidden_stack.pop()
            return
        if tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if any(self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            rows = [" | ".join(r) for r in self._table]
            self.tracker.add("table", "\n".join(rows))
            self._table = None
        elif re.fullmatch(r"h[1-6]", tag) or tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._hidden_stack or self._skip_depth and not self._in_title:
            return
        if self._in_title:
            self.title = (self.title or "") + data
            return
        if self._cell is not None:
            self._cell.append(data)
        else:
            self._buffer.append(data)

    def handle_comment(self, data: str) -> None:  # comments are never indexed
        return

    def _flush(self) -> None:
        text = " ".join("".join(self._buffer).split())
        self._buffer.clear()
        tag, self._current_tag = self._current_tag, None
        if not text:
            return
        if tag and re.fullmatch(r"h[1-6]", tag):
            self.tracker.heading(int(tag[1]), text)
        else:
            self.tracker.add("text", text)

    def close(self) -> None:
        super().close()
        self._flush()


def parse_html(content: bytes) -> ParsedDocument:
    collector = _HtmlCollector()
    collector.feed(_decode(content))
    collector.close()
    title = " ".join((collector.title or "").split()) or None
    first_h1 = next(
        (b.text for b in collector.tracker.blocks if b.kind == "heading" and b.level == 1), None
    )
    return ParsedDocument(title=first_h1 or title, blocks=collector.tracker.blocks)


# --------------------------------------------------------------------------- pdf


def parse_pdf(content: bytes) -> ParsedDocument:
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("PDF is encrypted")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ParseError(f"PDF has too many pages ({len(reader.pages)})")
        pages: list[list[str]] = []
        failures = 0
        for page in reader.pages:
            try:
                pages.append(dehyphenate(page.extract_text() or "").split("\n"))
            except Exception:  # noqa: BLE001  pypdf raises many types on malformed pages
                failures += 1
                pages.append([])
    except PyPdfError as exc:
        raise ParseError(f"cannot read PDF: {exc}") from exc
    if pages and failures == len(pages):
        raise ParseError("no page of the PDF could be read")
    cleaned = strip_repeated_lines(pages)
    tracker = _HeadingTracker()
    for number, lines in enumerate(cleaned, start=1):
        for para in split_paragraphs(normalise_space("\n".join(lines))):
            tracker.add("text", para, page=number)
    title = None
    try:
        title = (reader.metadata.title if reader.metadata else None) or None
    except Exception:  # noqa: BLE001
        title = None
    return ParsedDocument(title=title, blocks=tracker.blocks, page_label="page")


# --------------------------------------------------------------------------- docx / pptx


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_MEMBER_BYTES:
        raise ParseError(f"archive member {name} is too large ({info.file_size} bytes)")
    return archive.read(name)


def _xml(archive: zipfile.ZipFile, name: str) -> Element | None:
    data = _read_member(archive, name)
    if data is None:
        return None
    try:
        return SafeET.fromstring(data)  # type: ignore[no-any-return]
    except Exception as exc:  # noqa: BLE001  defusedxml raises several exception types
        raise ParseError(f"invalid XML in {name}: {exc}") from exc


def _open_zip(content: bytes) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ParseError(f"not a valid Office file: {exc}") from exc


def _docx_style_names(archive: zipfile.ZipFile) -> dict[str, str]:
    root = _xml(archive, "word/styles.xml")
    names: dict[str, str] = {}
    if root is None:
        return names
    for style in root.iter(f"{W}style"):
        style_id = style.get(f"{W}styleId")
        name = style.find(f"{W}name")
        if style_id and name is not None and name.get(f"{W}val"):
            names[style_id] = (name.get(f"{W}val") or "").lower()
    return names


def _docx_paragraph_text(paragraph: Element) -> str:
    parts: list[str] = []
    for run in paragraph.iter(f"{W}r"):
        props = run.find(f"{W}rPr")
        if props is not None and props.find(f"{W}vanish") is not None:
            continue
        for node in run:
            if node.tag == f"{W}t":
                parts.append(node.text or "")
            elif node.tag == f"{W}tab":
                parts.append("\t")
            elif node.tag in {f"{W}br", f"{W}cr"}:
                parts.append("\n")
    return "".join(parts)


def _heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None
    if style_name == "title":
        return 1
    match = re.fullmatch(r"heading (\d)", style_name)
    return int(match.group(1)) if match else None


def parse_docx(content: bytes) -> ParsedDocument:
    with _open_zip(content) as archive:
        root = _xml(archive, "word/document.xml")
        if root is None:
            raise ParseError("word/document.xml is missing")
        styles = _docx_style_names(archive)
    body = root.find(f"{W}body")
    if body is None:
        raise ParseError("DOCX has no body")
    tracker = _HeadingTracker()
    title: str | None = None
    for child in body:
        if child.tag == f"{W}p":
            text = _docx_paragraph_text(child)
            if not text.strip():
                continue
            style_el = child.find(f"{W}pPr/{W}pStyle")
            style_name = styles.get(style_el.get(f"{W}val") or "") if style_el is not None else None
            level = _heading_level(style_name)
            if level is not None:
                tracker.heading(level, text)
                if title is None:
                    title = text.strip()
            elif child.find(f"{W}pPr/{W}numPr") is not None:
                tracker.add("text", f"- {text.strip()}")
            else:
                tracker.add("text", text)
        elif child.tag == f"{W}tbl":
            rows = []
            for tr in child.iter(f"{W}tr"):
                cells = []
                for tc in tr.findall(f"{W}tc"):
                    cell_text = " ".join(
                        _docx_paragraph_text(p).strip() for p in tc.iter(f"{W}p")
                    ).strip()
                    cells.append(cell_text)
                if any(cells):
                    rows.append(" | ".join(cells))
            tracker.add("table", "\n".join(rows))
    return ParsedDocument(title=title, blocks=tracker.blocks)


def _a_paragraphs(element: Element) -> list[str]:
    out = []
    for para in element.iter(f"{A}p"):
        text = "".join(t.text or "" for t in para.iter(f"{A}t")).strip()
        if text:
            out.append(text)
    return out


def _rels(archive: zipfile.ZipFile, name: str) -> dict[str, tuple[str, str]]:
    root = _xml(archive, name)
    if root is None:
        return {}
    return {
        rel.get("Id", ""): (rel.get("Type", ""), rel.get("Target", ""))
        for rel in root.iter(f"{REL}Relationship")
    }


def _resolve(base_dir: str, target: str) -> str:
    parts = base_dir.split("/") if base_dir else []
    for piece in target.split("/"):
        if piece == "..":
            if parts:
                parts.pop()
        elif piece not in {".", ""}:
            parts.append(piece)
    return "/".join(parts)


def parse_pptx(content: bytes) -> ParsedDocument:
    with _open_zip(content) as archive:
        presentation = _xml(archive, "ppt/presentation.xml")
        if presentation is None:
            raise ParseError("ppt/presentation.xml is missing")
        rels = _rels(archive, "ppt/_rels/presentation.xml.rels")
        slide_paths = []
        for sld in presentation.iter(f"{P}sldId"):
            rel = rels.get(sld.get(f"{R}id") or "")
            if rel:
                slide_paths.append(_resolve("ppt", rel[1]))
        tracker = _HeadingTracker()
        title: str | None = None
        for number, path in enumerate(slide_paths, start=1):
            slide = _xml(archive, path)
            if slide is None:
                continue
            slide_title = None
            texts: list[str] = []
            tables: list[str] = []
            for shape in slide.iter(f"{P}sp"):
                ph = shape.find(f"{P}nvSpPr/{P}nvPr/{P}ph")
                body = shape.find(f"{P}txBody")
                paragraphs = _a_paragraphs(body if body is not None else shape)
                if ph is not None and ph.get("type") in {"title", "ctrTitle"}:
                    slide_title = " ".join(paragraphs) or slide_title
                elif ph is not None and ph.get("type") in {"sldNum", "dt", "ftr"}:
                    continue
                else:
                    texts.extend(paragraphs)
            for tbl in slide.iter(f"{A}tbl"):
                rows = []
                for tr in tbl.iter(f"{A}tr"):
                    cells = [" ".join(_a_paragraphs(tc)).strip() for tc in tr.findall(f"{A}tc")]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    tables.append("\n".join(rows))
            if slide_title:
                tracker.heading(1, slide_title, page=number)
                title = title or slide_title
            for text in texts:
                tracker.add("text", text, page=number)
            for table in tables:
                tracker.add("table", table, page=number)
            slide_dir, slide_name = path.rsplit("/", 1)
            slide_rels = _rels(archive, f"{slide_dir}/_rels/{slide_name}.rels")
            for rel_type, target in slide_rels.values():
                if rel_type.endswith("/notesSlide"):
                    notes = _xml(archive, _resolve(slide_dir, target))
                    if notes is not None:
                        for shape in notes.iter(f"{P}sp"):
                            ph = shape.find(f"{P}nvSpPr/{P}nvPr/{P}ph")
                            if ph is not None and ph.get("type") == "body":
                                for text in _a_paragraphs(shape):
                                    tracker.add("text", f"Speaker notes: {text}", page=number)
    return ParsedDocument(title=title, blocks=tracker.blocks, page_label="slide")


# --------------------------------------------------------------------------- registry

PARSERS: dict[str, Callable[[bytes], ParsedDocument]] = {
    "txt": parse_text,
    "md": parse_markdown,
    "markdown": parse_markdown,
    "html": parse_html,
    "htm": parse_html,
    "pdf": parse_pdf,
    "docx": parse_docx,
    "pptx": parse_pptx,
}


def parse_document(content: bytes, doc_type: str) -> ParsedDocument:
    """Parse by file type. Unknown types raise ``ParseError`` (they go to the dead-letter queue)."""
    parser = PARSERS.get(doc_type.lower())
    if parser is None:
        raise ParseError(f"unsupported document type: {doc_type!r}")
    try:
        return parser(content)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001  parsers must never crash a sync run
        raise ParseError(f"{doc_type} parser failed: {exc}") from exc
