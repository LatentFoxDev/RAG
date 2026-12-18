"""Bounded document extraction with source-preserving citation locations."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any

from .db import Store, uid

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_EXPANDED_DOCUMENT_BYTES = 40 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_PDF_PAGES = 500


class DocumentError(ValueError):
    """A document cannot be safely or meaningfully indexed."""


@dataclass
class ParsedDocument:
    title: str
    content: str
    kind: str
    metadata: dict[str, Any] = field(default_factory=dict)
    pdf_pages: list[str] = field(default_factory=list)
    pdf_data: bytes | None = field(default=None, repr=False)


def _check_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise DocumentError("文档没有可提取的文字。")
    if len(text) > MAX_TEXT_CHARS:
        raise DocumentError("文档提取后的文字过多，请拆分后上传。")
    if "\x00" in text:
        raise DocumentError("文件包含二进制内容，无法作为文本读取。")
    return text


def decode_text(data: bytes) -> tuple[str, str]:
    """Read common Chinese text encodings without silently replacing bad bytes."""
    encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        controls = sum(ord(char) < 32 and char not in "\n\r\t\f" for char in text)
        if controls:
            raise DocumentError("文件包含非文本控制字符，请提供 UTF-8 文本。")
        return _check_text(text), encoding
    raise DocumentError("无法识别文本编码，请将文件保存为 UTF-8 后上传。")


def parse_document(filename: str, data: bytes, *, allow_image_only: bool = False) -> ParsedDocument:
    """Extract TXT/Markdown, PDF or DOCX; never manufacture OCR or page numbers."""
    if not isinstance(data, bytes):
        raise DocumentError("文档内容必须是字节数据。")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError("文件超过 10 MB，请拆分后上传。")
    if not data:
        raise DocumentError("上传的文件为空。")
    name = PurePosixPath(filename.replace("\\", "/")).name
    suffix = PurePosixPath(name).suffix.lower()
    title = PurePosixPath(name).stem or "未命名文档"
    metadata: dict[str, Any] = {"filename": name, "size_bytes": len(data)}
    if suffix in {".txt", ".md", ".markdown"}:
        content, encoding = decode_text(data)
        metadata.update(encoding=encoding, content_scope="full_text", locator_type="character")
        return ParsedDocument(title, content, "text", metadata)
    if suffix == ".pdf":
        return _parse_pdf(title, data, metadata, allow_image_only=allow_image_only)
    if suffix == ".docx":
        return _parse_docx(title, data, metadata)
    raise DocumentError("支持的文件格式为 TXT、Markdown、PDF 和 DOCX。")


def _parse_pdf(
    title: str, data: bytes, metadata: dict[str, Any], *, allow_image_only: bool = False
) -> ParsedDocument:
    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("PDF 受密码保护，请先解密后上传。")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentError(f"PDF 超过 {MAX_PDF_PAGES} 页，请拆分后上传。")
        blocks: list[str] = []
        page_texts: list[str] = []
        empty_pages: list[int] = []
        page_metadata: list[dict[str, int]] = []
        total_chars = 0
        for number, page in enumerate(reader.pages, 1):
            extracted = (page.extract_text() or "").replace("\x00", "").strip()
            page_texts.append(extracted)
            total_chars += len(extracted)
            if total_chars > MAX_TEXT_CHARS:
                raise DocumentError("PDF 提取后的文字过多，请拆分后上传。")
            page_metadata.append({"page": number, "characters": len(extracted)})
            if not extracted:
                empty_pages.append(number)
                continue
            blocks.append(f"[第 {number} 页]\n{extracted}")
        if not blocks and not allow_image_only:
            raise DocumentError("PDF 未提取到可检索文字，可能是扫描件；请先进行 OCR 后上传。")
        if reader.metadata and isinstance(reader.metadata.title, str) and reader.metadata.title.strip():
            pdf_title = reader.metadata.title.strip()
            if pdf_title.lower() not in {"untitled", "anonymous"}:
                title = pdf_title[:500]
        metadata.update(
            page_count=len(reader.pages),
            pages=page_metadata,
            empty_pages=empty_pages,
            locator_type="page",
            content_scope="extracted_text" if blocks else "page_images_only",
            ocr_performed=False,
        )
        if blocks:
            headings = _pdf_outline_headings(reader)
            if headings:
                metadata["headings"] = headings
            paragraph_starts = _pdf_paragraph_starts(data, page_texts)
            if paragraph_starts:
                metadata["paragraph_starts"] = paragraph_starts
        if reader.metadata and isinstance(reader.metadata.author, str) and reader.metadata.author.strip():
            metadata["authors"] = [reader.metadata.author.strip()]
        if empty_pages:
            metadata["warnings"] = [
                "部分页面未提取到文字，可能包含扫描图像；这些页面未经过 OCR，文字检索不覆盖其内容。"
            ]
        return ParsedDocument(
            title, _check_text("\n\n".join(blocks)) if blocks else "", "pdf", metadata, page_texts, data
        )
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("PDF 解析失败，文件可能损坏或使用了不支持的编码。") from exc


def _pdf_outline_headings(reader):
    """Use a bookmark only if its title also appears as a line on its destination page."""
    from pypdf.errors import PdfReadError

    headings = {}
    try:
        stack = [(1, iter(reader.outline))]
        for _ in range(5000):
            if not stack:
                break
            level, items = stack[-1]
            item = next(items, None)
            if item is None:
                stack.pop()
            elif isinstance(item, list):
                stack.append((level + 1, iter(item)))
            else:
                number = reader.get_destination_page_number(item)
                title = " ".join(item.title.split())
                if 0 <= number < len(reader.pages) and title:
                    headings.setdefault(f"第 {number + 1} 页", {})[title] = (level, title)
    except (AttributeError, KeyError, TypeError, ValueError, PdfReadError, RecursionError):
        return {}
    return headings


def _pdf_paragraph_starts(data, page_texts):
    """Map layout blocks to unambiguous line starts in the stored text."""
    import pymupdf

    def key(line):
        return " ".join(unicodedata.normalize("NFKC", line).split())

    starts = {}
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            for index, text in enumerate(page_texts):
                if not text:
                    continue
                offsets = {}
                for match in re.finditer(r"[^\n]+", text):
                    line = key(match[0])
                    if len(line) >= 12:
                        offsets.setdefault(line, []).append(match.start())
                markers = set()
                for block in pdf[index].get_text("blocks", flags=pymupdf.TEXTFLAGS_TEXT):
                    first = next((key(line) for line in block[4].splitlines() if line.strip()), "")
                    positions = offsets.get(first, ())
                    if len(positions) == 1 and positions[0] > 0:
                        markers.add(positions[0])
                if markers:
                    starts[f"第 {index + 1} 页"] = sorted(markers)
    except (RuntimeError, ValueError, IndexError):
        # Text extraction is still usable when the optional layout signals fail.
        return {}
    return starts


def _parse_docx(title: str, data: bytes, metadata: dict[str, Any]) -> ParsedDocument:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 3000 or sum(item.file_size for item in entries) > MAX_EXPANDED_DOCUMENT_BYTES:
                raise DocumentError("DOCX 解压后的内容过大，请拆分后上传。")
            if any(item.flag_bits & 1 for item in entries):
                raise DocumentError("DOCX 受密码保护，请先解密后上传。")
        document = Document(BytesIO(data))
        blocks: list[str] = []
        headings: dict = {}
        paragraph_count = table_count = 0
        total_chars = 0
        for child in document.element.body:
            if child.tag == qn("w:p"):
                paragraph_count += 1
                paragraph = Paragraph(child, document)
                text = paragraph.text.strip()
                locator = f"段落 {paragraph_count}"
                style_id = paragraph.style.style_id if paragraph.style else ""
                if text and (heading := re.fullmatch(r"Heading([1-9])", style_id)):
                    name = " ".join(text.split())
                    headings[locator] = {name: (int(heading[1]), name)}
            elif child.tag == qn("w:tbl"):
                table_count += 1
                table = Table(child, document)
                text = "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows).strip()
                locator = f"表格 {table_count}"
            else:
                continue
            total_chars += len(text)
            if total_chars > MAX_TEXT_CHARS:
                raise DocumentError("DOCX 提取后的文字过多，请拆分后上传。")
            if text:
                blocks.append(f"[{locator}]\n{text}")
        metadata.update(
            paragraph_count=paragraph_count,
            table_count=table_count,
            locator_type="paragraph_or_table",
            content_scope="body_text",
            extraction_note="仅提取正文段落和表格；不包含批注、页眉页脚和图片文字，DOCX 不提供可靠页码。",
        )
        if headings:
            metadata["headings"] = headings
        return ParsedDocument(title, _check_text("\n\n".join(blocks)), "docx", metadata)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("DOCX 解析失败，文件可能损坏或不是有效的 Word 文档。") from exc


_SECTION = re.compile(r"^\[(?P<label>第\s+\d+\s+页|段落\s+\d+|表格\s+\d+)\][ \t]*\r?$", re.MULTILINE)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[dict[str, str]]:
    """Chunk exact source substrings without crossing extracted page/paragraph boundaries.

    Character locations are 1-based, inclusive, in the *stored content* (including
    extraction markers). Thus each quote remains independently verifiable.
    """
    if not isinstance(chunk_size, int) or not isinstance(overlap, int):
        raise ValueError("分块长度和重叠长度必须是整数。")
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("分块长度必须为正数，重叠长度必须满足 0 ≤ overlap < chunk_size。")
    if not text or not text.strip():
        return []
    sections: list[tuple[str, int, int]] = []
    markers = list(_SECTION.finditer(text))
    if not markers:
        sections.append(("正文", 0, len(text)))
    else:
        if markers[0].start():
            sections.append(("正文", 0, markers[0].start()))
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            sections.append((marker.group("label"), marker.end(), end))
    chunks: list[dict[str, str]] = []
    for label, start, section_end in sections:
        while start < section_end:
            end = min(start + chunk_size, section_end)
            if end < section_end:
                lower = start + max(overlap + 1, chunk_size // 2)
                for boundary in ("\n\n", "\n", "。", "！", "？", ". ", "; "):
                    found = text.rfind(boundary, lower, end)
                    if found >= 0:
                        end = found + len(boundary)
                        break
            excerpt = text[start:end]
            left = len(excerpt) - len(excerpt.lstrip())
            right = len(excerpt.rstrip())
            if right > left:
                chunks.append(
                    {
                        "text": excerpt[left:right],
                        "locator": f"{label} · 字符 {start + left + 1}–{start + right}",
                    }
                )
            if end >= section_end:
                break
            start = end - overlap
    return chunks


def add_document(
    store: Store,
    project_id: str,
    data: dict,
    *,
    pdf_data: bytes | None = None,
    pdf_pages: list[str] | None = None,
) -> dict:
    from .structured_chunks import section_chunks

    signature = hashlib.sha256(data["content"].encode("utf-8")).hexdigest()
    pdf_signature = hashlib.sha256(pdf_data).hexdigest() if pdf_data is not None else None
    if pdf_data is not None and (not isinstance(pdf_pages, list) or not pdf_pages):
        raise ValueError("保存 PDF 原件时必须提供完整的页面信息")
    with store.lock:
        for doc in store.list(project_id, "document"):
            if doc.get("metadata", {}).get("sha256") == signature:
                if pdf_data is None:
                    return doc
                asset = store.pdf_asset(project_id, doc["id"])
                if asset and asset["sha256"] == pdf_signature:
                    return doc
        document_id = uid()
        document = dict(
            title=data["title"],
            content=data["content"],
            url=data.get("url", ""),
            authors=data.get("authors", []),
            year=data.get("year"),
            kind=data.get("kind", "text"),
            metadata={
                **data.get("metadata", {}),
                "sha256": signature,
                "pdf_original_available": pdf_data is not None,
            },
        )
        chunks = section_chunks(document["content"], document["kind"], document["metadata"])
        if not chunks and pdf_data is None:
            raise ValueError("资料没有可检索的正文")
        records = [("document", document, document_id)]
        for i, chunk in enumerate(chunks):
            records.append(
                (
                    "chunk",
                    dict(document_id=document_id, title=document["title"], **chunk),
                    f"{document_id}-{i}",
                )
            )
        if pdf_data is None:
            return store.put_many(project_id, records)[0]
        with store.connect() as conn:
            result = store.put_many_in_transaction(conn, project_id, records)[0]
            conn.execute(
                "INSERT INTO pdf_assets VALUES (?,?,?,?,?)",
                (project_id, document_id, pdf_signature, pdf_data, len(pdf_pages)),
            )
            conn.executemany(
                "INSERT INTO pdf_pages VALUES (?,?,?,?)",
                [(project_id, document_id, index, text) for index, text in enumerate(pdf_pages, 1)],
            )
            return result
