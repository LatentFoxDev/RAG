from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from docx import Document
from pypdf import PdfWriter
from reportlab.pdfgen.canvas import Canvas

from research_agent import documents
from research_agent.documents import DocumentError, chunk_text, parse_document


def pdf_bytes(*pages: str) -> bytes:
    output = BytesIO()
    canvas = Canvas(output)
    canvas.setTitle("Evidence paper")
    for page in pages:
        if page:
            canvas.drawString(72, 700, page)
        canvas.showPage()
    canvas.save()
    return output.getvalue()


def test_text_encodings_and_markdown_are_preserved():
    for encoding in ("utf-8-sig", "gb18030", "utf-16"):
        parsed = parse_document("notes.md", "# 研究笔记\n\n有依据的结论。".encode(encoding))
        assert parsed.title == "notes"
        assert parsed.content == "# 研究笔记\n\n有依据的结论。"
        assert parsed.kind == "text"
        assert parsed.metadata["content_scope"] == "full_text"


@pytest.mark.parametrize(
    "filename,data,message",
    [
        ("empty.txt", b"", "为空"),
        ("empty.txt", b"   \n", "没有可提取"),
        ("binary.txt", b"a\x00b", "控制字符"),
        ("data.exe", b"binary", "支持的文件格式"),
        ("broken.pdf", b"not a pdf", "PDF 解析失败"),
        ("broken.docx", b"not a zip", "DOCX 解析失败"),
    ],
)
def test_invalid_documents_have_actionable_errors(filename, data, message):
    with pytest.raises(DocumentError, match=message):
        parse_document(filename, data)


def test_input_size_limit_is_checked_before_parsing(monkeypatch):
    monkeypatch.setattr(documents, "MAX_DOCUMENT_BYTES", 4)
    with pytest.raises(DocumentError, match="10 MB"):
        parse_document("large.pdf", b"abcde")


def test_pdf_keeps_actual_page_locations_and_does_not_invent_missing_pages():
    parsed = parse_document("paper.pdf", pdf_bytes("First page evidence", "", "Third page result"))
    assert parsed.title == "Evidence paper"
    assert parsed.metadata["page_count"] == 3
    assert parsed.metadata["empty_pages"] == [2]
    assert parsed.metadata["ocr_performed"] is False
    assert "[第 1 页]" in parsed.content
    assert "[第 3 页]" in parsed.content
    chunks = chunk_text(parsed.content)
    assert len(chunks) == 2
    assert chunks[0]["locator"].startswith("第 1 页")
    assert chunks[1]["locator"].startswith("第 3 页")
    assert all(chunk["text"] in parsed.content for chunk in chunks)


def test_image_only_or_blank_pdf_requires_ocr():
    writer = PdfWriter()
    writer.add_blank_page(width=600, height=800)
    output = BytesIO()
    writer.write(output)
    with pytest.raises(DocumentError, match="OCR"):
        parse_document("scan.pdf", output.getvalue())


def test_encrypted_pdf_is_not_silently_indexed():
    writer = PdfWriter()
    writer.add_blank_page(width=600, height=800)
    writer.encrypt("secret-password")
    output = BytesIO()
    writer.write(output)
    with pytest.raises(DocumentError, match="密码"):
        parse_document("encrypted.pdf", output.getvalue())


def test_docx_body_order_tables_and_honest_locations():
    document = Document()
    document.add_paragraph("先观察数据。")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "指标"
    table.cell(0, 1).text = "0.8"
    document.add_paragraph("再讨论限制。")
    output = BytesIO()
    document.save(output)
    parsed = parse_document("results.docx", output.getvalue())
    assert parsed.kind == "docx"
    assert parsed.content.index("先观察") < parsed.content.index("0.8") < parsed.content.index("再讨论")
    assert parsed.metadata["locator_type"] == "paragraph_or_table"
    assert "page_count" not in parsed.metadata
    assert [chunk["locator"].split(" · ")[0] for chunk in chunk_text(parsed.content)] == [
        "段落 1",
        "表格 1",
        "段落 2",
    ]


def test_docx_expansion_limit_prevents_compressed_bombs(monkeypatch):
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "a" * 1000)
    monkeypatch.setattr(documents, "MAX_EXPANDED_DOCUMENT_BYTES", 100)
    with pytest.raises(DocumentError, match="解压后的内容过大"):
        parse_document("bomb.docx", output.getvalue())


def test_chunks_have_real_overlap_and_exact_global_character_offsets():
    content = "[第 1 页]\n" + "abcdefghijklmnopqrstuvwxyz" * 3 + "\n\n[第 2 页]\n" + "SECOND" * 8
    chunks = chunk_text(content, chunk_size=30, overlap=8)
    assert len(chunks) > 3
    first_page = [chunk for chunk in chunks if chunk["locator"].startswith("第 1 页")]
    assert first_page[0]["text"][-8:] == first_page[1]["text"][:8]
    for chunk in chunks:
        begin, end = map(int, chunk["locator"].split("字符 ")[1].split("–"))
        assert content[begin - 1 : end] == chunk["text"]
        assert len(chunk["text"]) <= 30
        assert "[第 2 页]" not in chunk["text"]


def test_chunking_keeps_all_non_whitespace_characters():
    content = "First paragraph.\n\nSecond paragraph includes evidence.\nThird line."
    chunks = chunk_text(content, chunk_size=28, overlap=5)
    covered = set()
    for chunk in chunks:
        begin, end = map(int, chunk["locator"].split("字符 ")[1].split("–"))
        covered.update(range(begin - 1, end))
    assert all(index in covered for index, char in enumerate(content) if not char.isspace())
    assert chunk_text(" \n ") == []


@pytest.mark.parametrize("chunk_size,overlap", [(0, 0), (10, 10), (10, -1), (1, 2), (1.5, 0)])
def test_invalid_chunk_configuration_is_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("content", chunk_size=chunk_size, overlap=overlap)
