"""冻结未用于本轮生成器训练或选型的 QASA、QASPER 人工表格问答与原 PDF。"""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import pymupdf

from scripts.prepare_local_vlm_data import annotation_rows, figure_key, jsonl, paper_key, stable_key


def human_items(release, paper):
    if release == "test-B":
        yield from annotation_rows(paper, "testB")
        return
    caps = {f["file"]: f["caption"] for f in paper["figures_and_tables"]}
    for q, ans, refs in zip(
        paper["question"], paper["answer"], paper["referred_figures_tables"], strict=True
    ):
        if len(refs) != 1 or refs[0] not in caps or ans.get("unanswerable"):
            continue
        if ans.get("yes_no") is not None:
            answer = "Yes" if ans["yes_no"] else "No"
        else:
            answer = ans.get("free_form_answer") or ", ".join(ans.get("extractive_spans", []))
        if answer:
            yield q, answer, refs[0], caps[refs[0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("test-b", "test-c", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--pdf-dir", type=Path, action="append", required=True)
    parser.add_argument("--per-release", type=int, default=14)
    args = parser.parse_args()
    existing = {paper_key(p.stem): p for d in args.pdf_dir for p in d.glob("*.pdf")}
    used = {paper_key(r["paper_id"]) for p in args.exclude for r in jsonl(p) if "paper_id" in r}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pdfs").mkdir(exist_ok=True)
    plan = []
    seen = set(used)
    for release, path in (("test-B", args.test_b), ("test-C", args.test_c)):
        candidates = []
        for arxiv, record in json.loads(path.read_bytes()).items():
            pid = paper_key(arxiv)
            if pid in seen or not re.fullmatch(r"\d{4}\.\d{4,5}", pid):
                continue
            items = [
                (q.strip(), a.strip(), f, c)
                for q, a, f, c in human_items(release, record)
                if isinstance(q, str)
                and isinstance(a, str)
                and 7 < len(q) < 330
                and 0 < len(a) < 195
                and (figure_key(f) or ("",))[0] == "table"
                and len(c) >= 16
            ]
            if items:
                candidates.append((pid not in existing, stable_key("human-table-v25/" + pid), pid, items))
        for _, _, pid, items in sorted(candidates)[: args.per_release]:
            seen.add(pid)
            plan.append(
                {
                    "paper_id": pid,
                    "source_split": release,
                    "human_source": "QASA" if release == "test-B" else "QASPER",
                    "annotations": sorted(items, key=lambda q: stable_key(q[0])),
                    "file": str(existing.get(pid) or args.out / "pdfs" / (pid + ".pdf")),
                }
            )
    plan_file = args.out / "plan.json"
    encoded = json.dumps(plan, ensure_ascii=False, indent=2)
    if plan_file.exists() and plan_file.read_text(encoding="utf-8") != encoded:
        raise ValueError("已冻结的人工作答验证集发生变化")
    plan_file.write_text(encoded, encoding="utf-8")
    results = []
    for item in plan:
        file = Path(item["file"])
        url = "https://arxiv.org/pdf/" + item["paper_id"]
        try:
            if not file.exists():
                request = urllib.request.Request(
                    url, headers={"User-Agent": "ResearchAgent-LocalVLM/1.0 (academic evidence verification)"}
                )
                try:
                    with urllib.request.urlopen(request, timeout=14) as res:
                        raw = res.read(16 * 1024**2 + 1)
                    if not raw.startswith(b"%PDF-") or len(raw) > 16 * 1024**2:
                        raise ValueError("未得到不超过 16 MiB 的原始 PDF")
                    with pymupdf.open(stream=raw, filetype="pdf") as doc:
                        if len(doc) < 2:
                            raise ValueError("原始 PDF 缺页")
                    with file.open("xb") as f:
                        f.write(raw)
                finally:
                    time.sleep(3)
            raw = file.read_bytes()
            results.append(
                {
                    "paper_id": item["paper_id"],
                    "url": url,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "bytes": len(raw),
                }
            )
        except (ValueError, OSError) as exc:
            results.append({"paper_id": item["paper_id"], "url": url, "error": type(exc).__name__})
        (args.out / "downloads.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"planned": len(plan), "ready": sum("sha256" in r for r in results)}))


if __name__ == "__main__":
    main()
