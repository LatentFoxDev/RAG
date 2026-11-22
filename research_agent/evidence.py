"""Evidence checks validate provenance; they do not claim to prove scientific truth."""

import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalized_positions(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize whitespace while retaining offsets into the exact source string.

    Offsets are zero-based Unicode-codepoint positions, with an exclusive end.
    Collapsed whitespace is mapped to the entire source whitespace run. No case,
    punctuation or Unicode compatibility normalization is performed.
    """
    parts: list[str] = []
    positions: list[tuple[int, int]] = []
    whitespace = None
    for match in re.finditer(r"\s+|\S+", text):
        if match.group().isspace():
            if parts:
                whitespace = (match.start(), match.end())
            continue
        if whitespace is not None:
            parts.append(" ")
            positions.append(whitespace)
            whitespace = None
        parts.append(match.group())
        positions.extend((index, index + 1) for index in range(match.start(), match.end()))
    return "".join(parts), positions


def bind_evidence(items: list[dict], chunks: list[dict]) -> tuple[list[dict], list[str]]:
    by_id = {item["id"]: item for item in chunks}
    valid, errors, seen = [], [], set()
    normalized_chunks: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    for item in items:
        chunk = by_id.get(item.get("chunk_id"))
        quote = item.get("quote", "")
        if not chunk:
            errors.append("引用片段不存在或不在本次提供的资料中")
            continue
        if not isinstance(quote, str) or len(quote.strip()) < 8:
            errors.append("引用文字不能在原文片段中定位")
            continue
        normalized_quote = normalize(quote)
        if len(normalized_quote) < 8:
            errors.append("引用文字不能在原文片段中定位")
            continue
        if chunk["id"] not in normalized_chunks:
            normalized_chunks[chunk["id"]] = _normalized_positions(chunk["text"])
        normalized_text, offsets = normalized_chunks[chunk["id"]]
        index = normalized_text.find(normalized_quote)
        if index < 0:
            errors.append("引用文字不能在原文片段中定位")
            continue
        start = offsets[index][0]
        end = offsets[index + len(normalized_quote) - 1][1]
        actual_quote = chunk["text"][start:end]
        match_count = 0
        offset = index
        while offset >= 0:
            match_count += 1
            offset = normalized_text.find(normalized_quote, offset + 1)
        key = (chunk["id"], normalized_quote)
        if key in seen:
            continue
        seen.add(key)
        valid.append(
            dict(
                document_id=chunk["document_id"],
                chunk_id=chunk["id"],
                quote=actual_quote,
                locator=chunk["locator"],
                chunk_span={
                    "start": start,
                    "end": end,
                    "offset_basis": "unicode_codepoints_0based_half_open",
                    "match_count": match_count,
                },
            )
        )
    return valid, errors


STATUS_LABELS = {
    "supported": "模型判断支持（待人工复核）",
    "partial": "部分支持",
    "contradicted": "存在冲突",
    "insufficient": "证据不足",
    "unreviewed": "未审阅",
}


def source_scope(doc: dict) -> str:
    return {
        "abstract": "仅摘要",
        "web": "网页提取文本，未确认论文全文",
        "pdf": "PDF 文字层",
        "docx": "DOCX 提取文本",
        "text": "导入文本或笔记",
    }.get(doc.get("kind"), "导入文本")


def grounded_text(text: str, documents: list[dict]) -> str:
    """Remove generated URLs that have no stored source; never alter source quotations."""
    allowed = {doc.get("url", "").rstrip("/。.,;") for doc in documents}

    def replace_url(match):
        return match.group(0) if match.group(0).rstrip("/。.,;") in allowed else "[未登记的来源链接已移除]"

    return re.sub(r"https?://[^\s<>)\]]+", replace_url, text)


def render_report(output: dict, claims: list[dict], documents: list[dict], mode: str) -> str:
    lines = [
        f"# {grounded_text(output['title'], documents)}",
        "",
        "> 本报告由模型辅助整理。原文匹配不等于结论正确；请核查适用条件和研究局限。",
        "",
    ]
    if mode == "experiment":
        lines += ["> 以下是实验设计建议；系统没有执行实验，也没有生成实测结果。", ""]
    for section in output["sections"]:
        text = grounded_text(section["text"], documents)
        text = re.sub(r"\[(?:\d+(?:\s*[,，]\s*\d+)*|C\d+)\]", "", text)
        lines += [f"## {grounded_text(section['heading'], documents)}", "", text, ""]
        refs = sorted(set(i for i in section.get("claim_indices", []) if 0 <= i < len(claims)))
        if refs:
            lines += ["相关主张：" + "、".join(f"[C{i + 1}]" for i in refs), ""]
        else:
            lines += ["*本段未关联核验主张；其中的事实性表述需要补充证据。*", ""]
    lines += ["## 主张与证据", ""]
    by_id = {doc["id"]: doc for doc in documents}
    for index, claim in enumerate(claims):
        lines += [
            f"### [C{index + 1}] {grounded_text(claim['text'], documents)}",
            "",
            f"状态：{STATUS_LABELS.get(claim['status'], claim['status'])}。{grounded_text(claim['reason'], documents)}",
            "",
        ]
        for evidence in claim["evidence"]:
            doc = by_id.get(evidence["document_id"], {})
            title = doc.get("title", "来源")
            url = doc.get("url", "")
            label = f"[{title}]({url})" if url.startswith(("https://", "http://")) else title
            lines += [
                f"- {label} · {evidence['locator']} · 文档 ID `{evidence['document_id']}`",
                "",
                "> " + evidence["quote"].replace("\n", "\n> "),
                "",
            ]
    if output.get("limitations"):
        lines += (
            ["## 局限与未解决问题", ""]
            + [f"- {grounded_text(x, documents)}" for x in output["limitations"]]
            + [""]
        )
    if output.get("next_steps"):
        lines += (
            ["## 后续研究", ""] + [f"- {grounded_text(x, documents)}" for x in output["next_steps"]] + [""]
        )
    lines += ["## 资料范围", ""]
    for doc in documents:
        kind = source_scope(doc)
        lines += [f"- {doc['title']}（{kind}；导入时间 {doc['created_at']}）"]
    return "\n".join(lines) + "\n"
