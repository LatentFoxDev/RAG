import html
from io import BytesIO

from . import PROJECT_NAME


def export_report(report: dict, format: str) -> tuple[bytes, str, str]:
    body, title = report["body"], report["title"]
    filename = f"research-report-v{report['version']}"
    if format == "md":
        return body.encode("utf-8"), "text/markdown; charset=utf-8", filename + ".md"
    if format == "html":
        page = (
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f"<title>{html.escape(title)}</title><style>body{{max-width:900px;margin:48px auto;padding:24px;"
            "font:16px/1.8 system-ui;color:#172d31}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
            f"<body><pre>{html.escape(body)}</pre></body></html>"
        )
        return page.encode("utf-8"), "text/html; charset=utf-8", filename + ".html"
    if format == "docx":
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        document = Document()
        normal = document.styles["Normal"]
        normal.font.name = "Microsoft YaHei"
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        normal.element.get_or_add_rPr().append(fonts)
        for line in body.splitlines():
            if line.startswith("#"):
                level = min(len(line) - len(line.lstrip("#")), 3)
                document.add_heading(line.lstrip("# "), level=level)
            else:
                document.add_paragraph(line)
        output = BytesIO()
        document.save(output)
        return (
            output.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename + ".docx",
        )
    if format == "pdf":
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        style = ParagraphStyle("Chinese", fontName="STSong-Light", fontSize=10.5, leading=17, wordWrap="CJK")
        heading = ParagraphStyle(
            "Heading", parent=style, fontSize=15, leading=22, spaceBefore=12, spaceAfter=8
        )
        output = BytesIO()
        doc = SimpleDocTemplate(output, title=title, author=PROJECT_NAME, leftMargin=42, rightMargin=42)
        story = []
        for line in body.splitlines():
            if not line:
                story.append(Spacer(1, 7))
            else:
                story.append(
                    Paragraph(
                        html.escape(line.lstrip("# ") if line.startswith("#") else line),
                        heading if line.startswith("#") else style,
                    )
                )
        doc.build(story)
        return output.getvalue(), "application/pdf", filename + ".pdf"
    raise ValueError("不支持的导出格式")
