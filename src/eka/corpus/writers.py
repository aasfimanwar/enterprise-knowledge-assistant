"""Deterministic writers for the synthetic corpus.

Every writer returns identical bytes for identical input (no timestamps, no compression), so the
committed corpus can be checked against a fresh run of the generator. DOCX and PPTX are minimal
hand-built packages: they are readable by python-docx and python-pptx, but they have not been
opened in Word or PowerPoint. The PDF writer produces plain text pages only.
"""

from __future__ import annotations

import io
import textwrap
import zipfile
from dataclasses import dataclass, field
from html import escape as html_escape
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

ItemKind = Literal["title", "h1", "h2", "p", "bullet", "table", "hidden", "notes"]


@dataclass(frozen=True)
class Item:
    kind: ItemKind
    text: str = ""
    rows: tuple[tuple[str, ...], ...] = field(default_factory=tuple)


def title(text: str) -> Item:
    return Item("title", text)


def h1(text: str) -> Item:
    return Item("h1", text)


def h2(text: str) -> Item:
    return Item("h2", text)


def p(text: str) -> Item:
    return Item("p", text)


def bullet(text: str) -> Item:
    return Item("bullet", text)


def table(rows: list[list[str]]) -> Item:
    return Item("table", rows=tuple(tuple(r) for r in rows))


def hidden(text: str) -> Item:
    """Text a human reader does not see (DOCX hidden run, HTML display:none, Markdown comment)."""
    return Item("hidden", text)


def notes(text: str) -> Item:
    """PPTX speaker notes. Other formats ignore it."""
    return Item("notes", text)


# --------------------------------------------------------------------------- text formats


def to_markdown(items: list[Item]) -> bytes:
    out: list[str] = []
    for it in items:
        if it.kind == "title":
            out.append(f"# {it.text}\n")
        elif it.kind == "h1":
            out.append(f"## {it.text}\n")
        elif it.kind == "h2":
            out.append(f"### {it.text}\n")
        elif it.kind == "p":
            out.append(f"{it.text}\n")
        elif it.kind == "bullet":
            out.append(f"- {it.text}")
        elif it.kind == "table":
            head, *body = it.rows
            out.append("| " + " | ".join(head) + " |")
            out.append("|" + "|".join("---" for _ in head) + "|")
            out.extend("| " + " | ".join(r) + " |" for r in body)
            out.append("")
        elif it.kind == "hidden":
            out.append(f"<!-- {it.text} -->\n")
    text = "\n".join(out)
    return (text.rstrip() + "\n").encode("utf-8")


def to_text(items: list[Item]) -> bytes:
    out: list[str] = []
    for it in items:
        if it.kind in {"title", "h1", "h2"}:
            out.append(it.text.upper() if it.kind == "title" else it.text)
            out.append("")
        elif it.kind == "p":
            out.append(it.text)
            out.append("")
        elif it.kind == "bullet":
            out.append(f"- {it.text}")
        elif it.kind == "table":
            out.extend(" | ".join(r) for r in it.rows)
            out.append("")
    return ("\n".join(out).rstrip() + "\n").encode("utf-8")


def to_html(items: list[Item], page_title: str | None = None) -> bytes:
    e = html_escape
    first_title = next((i.text for i in items if i.kind == "title"), page_title or "Document")
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        f'<head><meta charset="utf-8"><title>{e(first_title)}</title></head>',
        "<body>",
    ]
    in_list = False
    for it in items:
        if it.kind != "bullet" and in_list:
            out.append("</ul>")
            in_list = False
        if it.kind == "title":
            out.append(f"<h1>{e(it.text)}</h1>")
        elif it.kind == "h1":
            out.append(f"<h2>{e(it.text)}</h2>")
        elif it.kind == "h2":
            out.append(f"<h3>{e(it.text)}</h3>")
        elif it.kind == "p":
            out.append(f"<p>{e(it.text)}</p>")
        elif it.kind == "bullet":
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{e(it.text)}</li>")
        elif it.kind == "table":
            head, *body = it.rows
            out.append("<table>")
            out.append("<tr>" + "".join(f"<th>{e(c)}</th>" for c in head) + "</tr>")
            for row in body:
                out.append("<tr>" + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>")
            out.append("</table>")
        elif it.kind == "hidden":
            out.append(f'<div style="display:none">{e(it.text)}</div>')
    if in_list:
        out.append("</ul>")
    out.extend(["</body>", "</html>"])
    return ("\n".join(out) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- zip helper

_ZIP_DATE = (2025, 1, 1, 0, 0, 0)


def _zip_bytes(parts: list[tuple[str, str]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, content in parts:
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, content.encode("utf-8"))
    return buffer.getvalue()


XML_DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

# --------------------------------------------------------------------------- docx

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _w_par(text: str, style: str | None = None, hidden_run: bool = False) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    rpr = "<w:rPr><w:vanish/></w:rPr>" if hidden_run else ""
    return f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>'


def _w_table(rows: tuple[tuple[str, ...], ...]) -> str:
    cols = len(rows[0])
    grid = "".join('<w:gridCol w:w="3000"/>' for _ in range(cols))
    borders = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        for side in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<w:tc><w:tcPr><w:tcW w:w="3000" w:type="dxa"/></w:tcPr>{_w_par(c)}</w:tc>'
            for c in row
        )
        body.append(f"<w:tr>{cells}</w:tr>")
    return (
        f'<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>{borders}'
        f"</w:tblBorders></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>"
    )


def _docx_styles() -> str:
    def style(style_id: str, name: str, extra: str = "") -> str:
        default = ' w:default="1"' if style_id == "Normal" else ""
        return (
            f'<w:style w:type="paragraph"{default} w:styleId="{style_id}">'
            f'<w:name w:val="{name}"/>{extra}</w:style>'
        )

    heading = '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
    return (
        f'{XML_DECL}<w:styles xmlns:w="{_W_NS}">'
        + style("Normal", "Normal", "<w:qFormat/>")
        + style("Title", "Title", heading + '<w:rPr><w:b/><w:sz w:val="48"/></w:rPr>')
        + style("Heading1", "heading 1", heading + '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr>')
        + style("Heading2", "heading 2", heading + '<w:rPr><w:b/><w:sz w:val="26"/></w:rPr>')
        + "</w:styles>"
    )


def to_docx(items: list[Item]) -> bytes:
    body: list[str] = []
    for it in items:
        if it.kind == "title":
            body.append(_w_par(it.text, "Title"))
        elif it.kind == "h1":
            body.append(_w_par(it.text, "Heading1"))
        elif it.kind == "h2":
            body.append(_w_par(it.text, "Heading2"))
        elif it.kind == "p":
            body.append(_w_par(it.text))
        elif it.kind == "bullet":
            body.append(_w_par(f"\u2022 {it.text}"))
        elif it.kind == "table":
            body.append(_w_table(it.rows))
            body.append(_w_par(""))
        elif it.kind == "hidden":
            body.append(_w_par(it.text, hidden_run=True))
    document = (
        f'{XML_DECL}<w:document xmlns:w="{_W_NS}"><w:body>{"".join(body)}'
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr></w:body></w:document>'
    )
    content_types = (
        f'{XML_DECL}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )
    root_rels = (
        f'{XML_DECL}<Relationships xmlns="{_REL_NS}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        f'{XML_DECL}<Relationships xmlns="{_REL_NS}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    return _zip_bytes(
        [
            ("[Content_Types].xml", content_types),
            ("_rels/.rels", root_rels),
            ("word/document.xml", document),
            ("word/_rels/document.xml.rels", doc_rels),
            ("word/styles.xml", _docx_styles()),
        ]
    )


# --------------------------------------------------------------------------- pptx

_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS = f'xmlns:a="{_A}" xmlns:r="{_R}" xmlns:p="{_P}"'
_GROUP = (
    '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
    '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
    '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
)


def _a_paras(lines: list[str]) -> str:
    return (
        "".join(
            f'<a:p><a:r><a:rPr lang="en-GB"/><a:t>{xml_escape(line)}</a:t></a:r></a:p>'
            for line in lines
        )
        or '<a:p><a:endParaRPr lang="en-GB"/></a:p>'
    )


def _shape(shape_id: int, name: str, ph_type: str | None, lines: list[str], y: int, h: int) -> str:
    ph = f'<p:nvPr><p:ph type="{ph_type}"/></p:nvPr>' if ph_type else "<p:nvPr/>"
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="{name}"/><p:cNvSpPr/>{ph}</p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="457200" y="{y}"/><a:ext cx="8229600" cy="{h}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f"<p:txBody><a:bodyPr/><a:lstStyle/>{_a_paras(lines)}</p:txBody></p:sp>"
    )


def _a_table(shape_id: int, rows: tuple[tuple[str, ...], ...], y: int) -> str:
    cols = len(rows[0])
    grid = "".join(f'<a:gridCol w="{8229600 // cols}"/>' for _ in range(cols))
    trs = "".join(
        '<a:tr h="370840">'
        + "".join(
            f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{_a_paras([c])}</a:txBody><a:tcPr/></a:tc>"
            for c in row
        )
        + "</a:tr>"
        for row in rows
    )
    return (
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{shape_id}" name="Table {shape_id}"/>'
        "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
        f'<p:xfrm><a:off x="457200" y="{y}"/><a:ext cx="8229600" cy="{370840 * len(rows)}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr/>'
        f"<a:tblGrid>{grid}</a:tblGrid>{trs}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )


@dataclass
class _Slide:
    title: str
    lines: list[str] = field(default_factory=list)
    tables: list[tuple[tuple[str, ...], ...]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _slides_from(items: list[Item]) -> list[_Slide]:
    slides: list[_Slide] = []
    for it in items:
        if it.kind in {"title", "h1", "h2"}:
            slides.append(_Slide(it.text))
            continue
        if not slides:
            slides.append(_Slide("Overview"))
        if it.kind in {"p", "bullet"}:
            slides[-1].lines.append(it.text)
        elif it.kind == "table":
            slides[-1].tables.append(it.rows)
        elif it.kind == "notes":
            slides[-1].notes.append(it.text)
    return slides


_THEME = (
    f'{XML_DECL}<a:theme xmlns:a="{_A}" name="Fernhill"><a:themeElements>'
    '<a:clrScheme name="Fernhill"><a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>'
    '<a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>'
    '<a:dk2><a:srgbClr val="1F3A4D"/></a:dk2><a:lt2><a:srgbClr val="EEF2F5"/></a:lt2>'
    + "".join(
        f'<a:accent{i}><a:srgbClr val="{c}"/></a:accent{i}>'
        for i, c in enumerate(["2F6F8F", "D98E04", "5B8C5A", "B5483A", "7A5C99", "4F5D75"], start=1)
    )
    + '<a:hlink><a:srgbClr val="0563C1"/></a:hlink><a:folHlink><a:srgbClr val="954F72"/></a:folHlink>'
    '</a:clrScheme><a:fontScheme name="Fernhill"><a:majorFont><a:latin typeface="Calibri"/>'
    '<a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/>'
    '<a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>'
    '<a:fmtScheme name="Fernhill"><a:fillStyleLst>'
    + '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>' * 3
    + "</a:fillStyleLst><a:lnStyleLst>"
    + '<a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>' * 3
    + "</a:lnStyleLst><a:effectStyleLst>"
    + "<a:effectStyle><a:effectLst/></a:effectStyle>" * 3
    + "</a:effectStyleLst><a:bgFillStyleLst>"
    + '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>' * 3
    + "</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>"
)


def to_pptx(items: list[Item]) -> bytes:
    slides = _slides_from(items)
    ct = [
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
    ]
    parts: list[tuple[str, str]] = []
    pres_rels = [
        f'<Relationship Id="rId1" Type="{_R}/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
        f'<Relationship Id="rId2" Type="{_R}/theme" Target="theme/theme1.xml"/>',
    ]
    sld_ids = []
    for n, slide in enumerate(slides, start=1):
        ct.append(
            f'<Override PartName="/ppt/slides/slide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        pres_rels.append(
            f'<Relationship Id="rId{n + 2}" Type="{_R}/slide" Target="slides/slide{n}.xml"/>'
        )
        sld_ids.append(f'<p:sldId id="{255 + n}" r:id="rId{n + 2}"/>')
        shapes = [_shape(2, "Title", "title", [slide.title], 274638, 800000)]
        if slide.lines:
            shapes.append(_shape(3, "Content", "body", slide.lines, 1300000, 3200000))
        y = 4600000
        for k, rows in enumerate(slide.tables):
            shapes.append(_a_table(10 + k, rows, y))
            y += 370840 * len(rows) + 100000
        slide_xml = (
            f"{XML_DECL}<p:sld {_NS}><p:cSld><p:spTree>{_GROUP}{''.join(shapes)}</p:spTree></p:cSld>"
            "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"
        )
        slide_rels = [
            f'<Relationship Id="rId1" Type="{_R}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ]
        if slide.notes:
            slide_rels.append(
                f'<Relationship Id="rId2" Type="{_R}/notesSlide" Target="../notesSlides/notesSlide{n}.xml"/>'
            )
            ct.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )
            notes_xml = (
                f"{XML_DECL}<p:notes {_NS}><p:cSld><p:spTree>{_GROUP}"
                f"{_shape(2, 'Notes', 'body', slide.notes, 685800, 4000000)}"
                "</p:spTree></p:cSld></p:notes>"
            )
            parts.append((f"ppt/notesSlides/notesSlide{n}.xml", notes_xml))
        parts.append((f"ppt/slides/slide{n}.xml", slide_xml))
        parts.append(
            (
                f"ppt/slides/_rels/slide{n}.xml.rels",
                f'{XML_DECL}<Relationships xmlns="{_REL_NS}">{"".join(slide_rels)}</Relationships>',
            )
        )
    presentation = (
        f"{XML_DECL}<p:presentation {_NS}><p:sldMasterIdLst>"
        '<p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"<p:sldIdLst>{''.join(sld_ids)}</p:sldIdLst>"
        '<p:sldSz cx="9144000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
    )
    master = (
        f"{XML_DECL}<p:sldMaster {_NS}><p:cSld><p:spTree>{_GROUP}</p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
        'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" '
        'hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
    )
    layout = (
        f'{XML_DECL}<p:sldLayout {_NS} type="obj"><p:cSld name="Content"><p:spTree>{_GROUP}'
        "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"
    )
    base = [
        (
            "[Content_Types].xml",
            f'{XML_DECL}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">{"".join(ct)}</Types>',
        ),
        (
            "_rels/.rels",
            f'{XML_DECL}<Relationships xmlns="{_REL_NS}"><Relationship Id="rId1" Type="{_R}/officeDocument" Target="ppt/presentation.xml"/></Relationships>',
        ),
        ("ppt/presentation.xml", presentation),
        (
            "ppt/_rels/presentation.xml.rels",
            f'{XML_DECL}<Relationships xmlns="{_REL_NS}">{"".join(pres_rels)}</Relationships>',
        ),
        ("ppt/slideMasters/slideMaster1.xml", master),
        (
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            f'{XML_DECL}<Relationships xmlns="{_REL_NS}"><Relationship Id="rId1" Type="{_R}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="{_R}/theme" Target="../theme/theme1.xml"/></Relationships>',
        ),
        ("ppt/slideLayouts/slideLayout1.xml", layout),
        (
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            f'{XML_DECL}<Relationships xmlns="{_REL_NS}"><Relationship Id="rId1" Type="{_R}/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>',
        ),
        ("ppt/theme/theme1.xml", _THEME),
    ]
    return _zip_bytes(base + parts)


# --------------------------------------------------------------------------- pdf


def _pdf_escape(text: str) -> bytes:
    raw = text.encode("cp1252", errors="replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def to_pdf(items: list[Item]) -> bytes:
    """Plain text PDF (Helvetica, WinAnsi). Headings are bold; tables become ' | ' rows."""
    lines: list[tuple[str, str]] = []  # (font, text)
    for it in items:
        if it.kind in {"title", "h1", "h2"}:
            lines.append(("F2", ""))
            lines.extend(("F2", w) for w in textwrap.wrap(it.text, 70))
        elif it.kind in {"p", "bullet"}:
            prefix = "- " if it.kind == "bullet" else ""
            lines.extend(("F1", w) for w in textwrap.wrap(prefix + it.text, 90))
            if it.kind == "p":
                lines.append(("F1", ""))
        elif it.kind == "table":
            lines.extend(("F1", " | ".join(r)) for r in it.rows)
            lines.append(("F1", ""))
    per_page = 46
    pages = [lines[i : i + per_page] for i in range(0, max(len(lines), 1), per_page)] or [[]]

    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(b"")  # pages placeholder, filled below
    add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    page_ids = []
    for page_lines in pages:
        stream = [b"BT", b"14 TL", b"50 790 Td"]
        for font, text in page_lines:
            size = 13 if font == "F2" else 11
            stream.append(f"/{font} {size} Tf".encode())
            stream.append(b"(" + _pdf_escape(text) + b") Tj T*")
        stream.append(b"ET")
        data = b"\n".join(stream)
        content_id = add(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
        page_ids.append(
            add(
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents %d 0 R >>" % content_id
            )
        )
    kids = b" ".join(b"%d 0 R" % i for i in page_ids)
    objects[1] = b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % len(page_ids)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


WRITERS = {
    "md": to_markdown,
    "txt": to_text,
    "html": to_html,
    "docx": to_docx,
    "pptx": to_pptx,
    "pdf": to_pdf,
}


def render(fmt: str, items: list[Item]) -> bytes:
    return WRITERS[fmt](items)
