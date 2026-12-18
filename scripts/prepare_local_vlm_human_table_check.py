"""核对人工参考图表的原页，分别冻结单页配对与未经人工补页的正文 BM25 候选。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

from research_agent.evidence import normalize
from research_agent.multimodal import render_page
from research_agent.retrieval import rank_chunks
from scripts.local_vlm_pdf_tables import SCHEMA, extract_tables
from scripts.prepare_local_vlm_data import (
    INSUFFICIENT,
    figure_pages,
    match_page,
    stable_key,
    validate_answer,
    visual_answer_row,
)
from scripts.prepare_local_vlm_figure_pairs import exact_figure


def annotation_ids(paper, question, answer, label, caption):
    question_id = f"{paper}:{stable_key(question)[:14]}"
    contents = json.dumps([question, answer, label, caption], ensure_ascii=False, separators=(",", ":"))
    return question_id, f"{question_id}:{stable_key(contents)[:16]}"


def question_contains_answer(question, answer):
    value = normalize(answer).casefold()
    if value in ("yes", "no"):
        return False
    return bool(
        value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", normalize(question).casefold())
    )


def build(args):
    plan = json.loads((args.input / "plan.json").read_bytes())
    downloads = {r["paper_id"]: r for r in json.loads((args.input / "downloads.json").read_bytes())}
    if len(plan) != len(downloads):
        raise ValueError("原 PDF 获取还没有结束")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "assets").mkdir()
    records, retrieval, audit = [], [], []
    counts = Counter()
    legacy = args.case_ids == "legacy"
    rules_path = args.input / "manual-provenance-audit.json"
    rules = json.loads(rules_path.read_bytes()) if not legacy and rules_path.is_file() else {}
    seen = set()
    for item in plan:
        paper = item["paper_id"]
        stored = downloads[paper]
        if "sha256" not in stored:
            counts["unavailable_predeclared_pdf"] += 1
            continue
        raw = Path(item["file"]).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != stored["sha256"]:
            raise ValueError("人工标注对应的原 PDF 指纹发生变化")
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            texts = [page.get_text() for page in doc]
            figure_index = figure_pages(texts)
            page_map = [
                {
                    "id": str(i),
                    "document_id": paper,
                    "title": "",
                    "locator": f"第 {i} 页",
                    "text": normalize(t),
                }
                for i, t in enumerate(texts, 1)
                if t.strip()
            ]
            if len(page_map) < 4:
                continue
            assets = {}

            def source(n):
                if n not in assets:
                    image = render_page(raw, n)
                    image_sha = hashlib.sha256(image).hexdigest()
                    file = f"assets/{image_sha}.png"
                    if not (args.out / file).exists():
                        (args.out / file).write_bytes(image)
                    page = {
                        "kind": "page_image",
                        "document_id": paper,
                        "source_scope": "公开论文原始 PDF",
                        "title": doc.metadata.get("title") or paper,
                        "locator": f"第 {n} 页",
                        "page_number": n,
                        "pdf_sha256": sha,
                        "image_sha256": image_sha,
                        "text": normalize(texts[n - 1])[:1500],
                    }
                    tables = extract_tables(doc[n - 1])
                    if tables:
                        page["pdf_tables"] = {
                            "schema": SCHEMA,
                            "pdf_sha256": sha,
                            "page_number": n,
                            "tables": tables,
                        }
                    assets[n] = (page, file)
                return assets[n]

            taken = 0
            for q, answer, label, caption in item["annotations"]:
                found = match_page(figure_index, label, caption)
                echo = answer.casefold() in q.casefold() if legacy else question_contains_answer(q, answer)
                if not found or echo:
                    continue
                qid, aid = annotation_ids(paper, q, answer, label, caption)
                if not legacy and aid in seen:
                    continue
                rule = rules.get(qid)
                known_absent = bool(rule and rule["decision"] == "published_reference_says_insufficient")
                if known_absent and (rule["reference"] != answer or rule["pdf_sha256"] != sha):
                    raise ValueError("已核定的缺证判断与当前原文不符")
                gold, key, _ = found
                question = (
                    q if args.question_form == "original" else f"Using Table {key[1]} in this paper, {q}"
                )
                ranked = [int(x["id"]) for x in rank_chunks(question, page_map, limit=len(page_map))]
                wrong = next(
                    (
                        n
                        for n in ranked
                        if n != gold
                        and not exact_figure(texts[n - 1], key)
                        and normalize(answer).casefold() not in normalize(texts[n - 1]).casefold()
                    ),
                    None,
                )
                if wrong is None:
                    continue
                seen.add(aid)

                def row(numbers, status, mode):
                    srcs = []
                    images = {}
                    gold_id = None
                    for j, n in enumerate(numbers, 1):
                        s, file = source(n)
                        sid = "P" + str(j)
                        srcs.append({**s, "source_id": sid})
                        images[sid] = file
                        if n == gold:
                            gold_id = sid
                    result = visual_answer_row(
                        f"human-v25:{qid if legacy else aid}:{mode}",
                        paper,
                        question,
                        answer,
                        srcs,
                        images,
                        gold_id or "P1",
                        item["human_source"] + "-" + mode,
                        provenance={
                            "question_id": qid,
                            **({} if legacy else {"annotation_id": aid, "source_answer": answer}),
                            "release": item["source_split"],
                            "human_source": item["human_source"],
                            "raw_question": q,
                            "gold_table": label,
                            "gold_caption": caption,
                            "gold_page": gold,
                            "candidate_pages": numbers,
                            "pdf_sha256": sha,
                        },
                    )
                    if status == "insufficient" or known_absent:
                        result["target"] = INSUFFICIENT
                    if not validate_answer(result["target"], srcs, list(images.items())):
                        raise ValueError("引用无法绑定到原始来源")
                    return result

                records.append(row([gold], "answerable", "present"))
                records.append(row([wrong], "insufficient", "withdrawn"))
                nums = ranked[:4]
                gold_in = gold in nums
                if gold_in or all(
                    not exact_figure(texts[n - 1], key)
                    and normalize(answer).casefold() not in normalize(texts[n - 1]).casefold()
                    for n in nums
                ):
                    retrieval.append(row(nums, "answerable" if gold_in else "insufficient", "bm25"))
                audit.append(
                    {
                        "id": qid,
                        **(
                            {}
                            if legacy
                            else {"annotation_id": aid, "answerable_from_paper": not known_absent}
                        ),
                        "human_source": item["human_source"],
                        "paper": paper,
                        "gold_page": gold,
                        "wrong": wrong,
                        "bm25_top4": nums,
                        "annotated_page_in_top4": gold_in,
                        "structured_table_on_gold": any(
                            t["table"].casefold() == "table " + key[1]
                            for t in source(gold)[0].get("pdf_tables", {}).get("tables", [])
                        ),
                    }
                )
                counts[item["human_source"]] += 1
                taken += 1
                if taken == 2:
                    break
    result = {}
    for task, samples in (("paired", records), ("bm25", retrieval)):
        for mode in ("cells", "plain"):
            path = args.out / f"{task}-{mode}.jsonl"
            with path.open("x", encoding="utf-8", newline="\n") as f:
                for r in samples:
                    data = r
                    if mode == "plain":
                        sources = [
                            {k: v for k, v in s.items() if k != "pdf_tables"} for s in r["payload"]["sources"]
                        ]
                        data = {**r, "payload": {**r["payload"], "sources": sources}}
                    f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
            result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {
        "question_form": args.question_form,
        "id_scheme": args.case_ids,
        "counts": counts,
        "unique_papers": len({q["paper"] for q in audit}),
        "original_questions": len({q["id"] for q in audit}),
        "annotation_records": len(audit),
        "with_structured_table": sum(q["structured_table_on_gold"] for q in audit),
        "retrieved_annotated_page": sum(q["annotated_page_in_top4"] for q in audit),
        "human_provenance_card": "https://huggingface.co/datasets/google/spiqa/blob/main/README.md",
        "predeclared_plan_sha256": hashlib.sha256((args.input / "plan.json").read_bytes()).hexdigest(),
        "files": result,
        "audit": audit,
    }
    (args.out / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "audit"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--question-form", choices=("original", "named"), default="original")
    parser.add_argument("--case-ids", choices=("annotation", "legacy"), default="annotation")
    build(parser.parse_args())
