"""Freeze a small, reproducible Open RAGBench PDF sample before model evaluation."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import pymupdf

SEED = "research-agent-standard-rag-20261103-v1"
TARGET_PAPERS = 12
DISTRACTOR_PAPERS = 4
MAX_PAGES = 25
MAX_PDF_BYTES = 10 * 1024 * 1024  # Match the workbench's real upload limit.
ID_PATTERN = re.compile(r"\d{4}\.\d{4,5}v\d+\Z")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def order(values, namespace):
    return sorted(values, key=lambda value: (digest(f"{SEED}:{namespace}:{value}".encode()), value))


def base_id(value: str) -> str:
    return re.sub(r"v\d+$", "", value)


def load_metadata(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != "63f6b052ff83508b08e242db42263ee708815c26":
        raise ValueError("Open RAGBench 版本不一致")
    result = {}
    for name in ("queries", "answers", "qrels", "pdf_urls"):
        raw = (directory / f"{name}.json").read_bytes()
        if digest(raw) != manifest["files"][f"{name}.json"]["sha256"]:
            raise ValueError(f"数据哈希不一致：{name}")
        result[name] = json.loads(raw)
    if set(result["queries"]) != set(result["answers"]) or set(result["queries"]) != set(result["qrels"]):
        raise ValueError("问题、答案与标注数量不一致")
    return manifest, result


def candidates(metadata: dict, excluded: set[str]) -> tuple[list, list]:
    grouped = defaultdict(lambda: {"text": [], "visual": []})
    positive_bases = {base_id(row["doc_id"]) for row in metadata["qrels"].values()}
    for qid, item in metadata["queries"].items():
        doc = metadata["qrels"][qid]["doc_id"]
        answer = metadata["answers"][qid]
        source = item.get("source")
        if (
            not ID_PATTERN.fullmatch(doc)
            or doc not in metadata["pdf_urls"]
            or base_id(doc) in excluded
            or not isinstance(item.get("query"), str)
            or not item["query"].strip()
            or not isinstance(answer, str)
            or not answer.strip()
            or source not in {"text", "text-image", "text-table", "text-table-image"}
        ):
            continue
        grouped[doc]["text" if source == "text" else "visual"].append(qid)
    targets = order((doc for doc, groups in grouped.items() if groups["text"] and groups["visual"]), "target")
    distractors = order(
        (
            doc
            for doc in metadata["pdf_urls"]
            if ID_PATTERN.fullmatch(doc)
            and base_id(doc) not in positive_bases
            and base_id(doc) not in excluded
        ),
        "distractor",
    )
    return targets, distractors


def inspect_pdf(raw: bytes) -> int:
    if len(raw) > MAX_PDF_BYTES or not raw.startswith(b"%PDF"):
        raise ValueError("PDF 超过工作台上传上限或不是 PDF")
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        pages = doc.page_count
    if not 1 <= pages <= MAX_PAGES:
        raise ValueError(f"PDF 页数超出预定范围：{pages}")
    return pages


def download_pdf(url: str) -> tuple[bytes, int]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "arxiv.org" or not parsed.path.startswith("/pdf/"):
        raise ValueError("原始 PDF 地址不在允许范围内")
    request = urllib.request.Request(url, headers={"User-Agent": "RAG-Evaluation/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        final = urllib.parse.urlparse(response.geturl())
        if final.scheme != "https" or final.hostname not in {"arxiv.org", "export.arxiv.org"}:
            raise ValueError("PDF 跳转离开 arXiv")
        raw = response.read(MAX_PDF_BYTES + 1)
    return raw, inspect_pdf(raw)


def prepare(metadata_dir: Path, output: Path, excluded: set[str], reuse_dir: Path | None = None):
    manifest, metadata = load_metadata(metadata_dir)
    target_order, distractor_order = candidates(metadata, excluded)
    plan = {
        "seed": SEED,
        "target_papers": TARGET_PAPERS,
        "distractor_papers": DISTRACTOR_PAPERS,
        "max_pdf_bytes": MAX_PDF_BYTES,
        "max_pages": MAX_PAGES,
        "metadata_revision": manifest["revision"],
        "metadata_sha256": digest((metadata_dir / "manifest.json").read_bytes()),
        "excluded_prior_paper_ids": sorted(excluded),
        "selection": "fixed hash order; choose first accessible PDFs within size and page limits; one text and one non-text-source question per target paper",
        "pre_evaluation_amendment": "10 MiB replaces initial 20 MB bound to match the workbench upload limit; changed before any retrieval or model scoring.",
        "target_candidates": target_order,
        "distractor_candidates": distractor_order,
        "limits": [
            "Questions and references are automatically generated; relevance labels are incomplete.",
            "Stratified sample, not representative of the dataset distribution.",
            "No page-level relevance labels; source modality does not prove image necessity.",
            "Pretraining and other historical overlap cannot be ruled out.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "pdfs").mkdir()
    (output / "selection-plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    attempts, accepted, seen = [], [], set()
    reuse = {}
    if reuse_dir is not None:
        old = json.loads((reuse_dir / "sample.json").read_text(encoding="utf-8"))
        reuse = {item["document_id"]: item for item in old["documents"]}
    for role, ordered, target in (
        ("target", target_order, TARGET_PAPERS),
        ("distractor", distractor_order, DISTRACTOR_PAPERS),
    ):
        count = 0
        for doc in ordered:
            if base_id(doc) in seen:
                continue
            url = metadata["pdf_urls"][doc]
            try:
                if doc in reuse:
                    raw = (reuse_dir / reuse[doc]["relative_path"]).read_bytes()
                    if digest(raw) != reuse[doc]["sha256"]:
                        raise ValueError("已有 PDF 哈希不一致")
                    pages = inspect_pdf(raw)
                else:
                    raw, pages = download_pdf(url)
                path = output / "pdfs" / f"{doc}.pdf"
                with path.open("xb") as stream:
                    stream.write(raw)
                accepted.append(
                    {
                        "document_id": doc,
                        "role": role,
                        "url": url,
                        "pages": pages,
                        "bytes": len(raw),
                        "sha256": digest(raw),
                        "relative_path": f"pdfs/{doc}.pdf",
                    }
                )
                seen.add(base_id(doc))
                attempts.append({"document_id": doc, "role": role, "status": "accepted"})
                count += 1
                print(f"{role}: accepted {count}/{target}, pages={pages}, id={doc}", flush=True)
            except (ValueError, OSError, urllib.error.URLError, RuntimeError) as exc:
                attempts.append(
                    {
                        "document_id": doc,
                        "role": role,
                        "status": "unavailable_or_outside_bounds",
                        "error_type": type(exc).__name__,
                    }
                )
                print(f"{role}: skipped {doc}: {type(exc).__name__}", flush=True)
            with (output / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(attempts[-1], ensure_ascii=False) + "\n")
            if count >= target:
                break
            time.sleep(0.2)
        if count < target:
            raise RuntimeError(f"未能下载足够的 {role} 文档；保留已有文件供检查")
    queries = []
    for doc in (item["document_id"] for item in accepted if item["role"] == "target"):
        doc_q = [qid for qid, value in metadata["qrels"].items() if value["doc_id"] == doc]
        text_ids = [qid for qid in doc_q if metadata["queries"][qid].get("source") == "text"]
        visual_ids = [
            qid
            for qid in doc_q
            if metadata["queries"][qid].get("source") in {"text-image", "text-table", "text-table-image"}
        ]
        for group, ids in (("text", text_ids), ("visual_source", visual_ids)):
            qid = order(ids, f"query:{doc}:{group}")[0]
            item = metadata["queries"][qid]
            queries.append(
                {
                    "query_id": qid,
                    "document_id": doc,
                    "group": group,
                    "source": item["source"],
                    "type": item["type"],
                    "query": item["query"],
                    "reference_answer": metadata["answers"][qid],
                    "section_id": metadata["qrels"][qid]["section_id"],
                }
            )
    sample = {
        "selection_plan_sha256": digest((output / "selection-plan.json").read_bytes()),
        "documents": accepted,
        "queries": queries,
        "query_count": len(queries),
        "target_papers": TARGET_PAPERS,
        "distractor_papers": DISTRACTOR_PAPERS,
    }
    with (output / "sample.json").open("x", encoding="utf-8") as stream:
        json.dump(sample, stream, ensure_ascii=False, indent=2)
    return sample
