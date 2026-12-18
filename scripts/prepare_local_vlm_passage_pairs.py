"""从 QASPER 存档构造同论文的正文可答与撤去标注依据的配对题。"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from research_agent.evidence import normalize
from research_agent.retrieval import tokenize
from scripts.local_vlm_passages import intervals
from scripts.prepare_local_vlm_data import INSUFFICIENT, jsonl, paper_key, validate_answer


def key(text):
    return hashlib.sha256(("qasper-passage-v1|" + text).encode()).hexdigest()


def paper_ids(files):
    result = set()
    for path in files:
        for row in jsonl(path):
            ids = [row["paper_id"], *(s["document_id"] for s in row.get("payload", {}).get("sources", ()))]
            result.update(
                paper_key(match[0]) for name in ids if (match := re.search(r"\d{4}\.\d{4,5}", name))
            )
    return result


def from_paper(paper, record, split):
    sections = [
        (f"{i + 1}.{j + 1}", paragraph)
        for i, section in enumerate(record["full_text"])
        for j, paragraph in enumerate(section["paragraphs"])
        if 70 <= len(paragraph) <= 1250
    ]
    for qa in sorted(record["qas"], key=lambda q: key(q["question_id"])):
        qid, question = qa["question_id"], qa["question"].strip()
        answers = [a["answer"] for a in qa["answers"]]
        if not question or any(a.get("unanswerable") or a.get("yes_no") is not None for a in answers):
            continue
        references = {normalize(v) for a in answers for v in a.get("evidence", ())}
        options = [
            (normalize(a["extractive_spans"][0]), set(map(normalize, a["evidence"])))
            for a in answers
            if len(a.get("extractive_spans", ())) == 1
            and 4 <= len(normalize(a["extractive_spans"][0])) <= 120
        ]
        for answer, annotated in options:
            found = [
                (loc, text, text[left:right])
                for loc, text in sections
                if normalize(text) in annotated
                for left, right in intervals(text)
                if answer in normalize(text[left:right]) and len(normalize(text[left:right])) >= 12
            ]
            if not found:
                continue
            loc, original, quote = min(found, key=lambda x: (len(x[2]), x[0]))
            banned = {normalize(x).casefold() for a in answers for x in a.get("extractive_spans", ()) if x}
            distractors = [
                (position, text)
                for position, text in sections
                if normalize(text) not in references
                and not any(gold in normalize(text).casefold() for gold in banned)
                and not any(normalize(text) in ref or ref in normalize(text) for ref in references if ref)
            ]
            terms = set(tokenize(question))
            ranked = sorted(
                distractors, key=lambda x: (-len(terms.intersection(tokenize(x[1]))), key(qid + x[0]))
            )
            if len({normalize(text) for _, text in ranked[:3]}) < 3:
                continue
            packet = []
            for available, candidates in ((True, [(loc, original), *ranked[:2]]), (False, ranked[:3])):
                sources = []
                gold_id = None
                for i, (pos, passage) in enumerate(
                    sorted(candidates, key=lambda x: key(qid + "|" + x[0])), 1
                ):
                    sid = f"T{i}"
                    sources.append(
                        {
                            "source_id": sid,
                            "kind": "chunk",
                            "document_id": paper,
                            "chunk_id": f"{paper}:{pos}",
                            "title": record["title"],
                            "locator": "QASPER " + pos,
                            "source_scope": "QASPER 论文原文段落",
                            "text": passage,
                        }
                    )
                    if pos == loc:
                        gold_id = sid
                target = (
                    {
                        "status": "answerable",
                        "claims": [{"text": answer, "references": [{"source_id": gold_id, "quote": quote}]}],
                    }
                    if available
                    else INSUFFICIENT
                )
                if not validate_answer(target, sources, []):
                    raise ValueError(f"{qid} 正文注释与来源不符")
                packet.append(
                    {
                        "id": f"qasper-passage:{qid}:{'present' if available else 'withheld'}",
                        "paper_id": paper,
                        "origin": "qasper-passage-present" if available else "qasper-passage-withheld",
                        "task": "answer",
                        "payload": {"question": question, "sources": sources, "history": []},
                        "images": {},
                        "target": target,
                        "provenance": {
                            "release": "QASPER v0.3",
                            "split": split,
                            "question_id": qid,
                            "annotated_paragraph": loc,
                            "source_sha256": hashlib.sha256(original.encode()).hexdigest(),
                        },
                    }
                )
            return packet
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--papers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.source.name != f"qasper-{args.split}-v0.3.json" or args.papers < 1:
        parser.error("必须使用标明官方划分的原始文件和正整数篇数")
    original = args.source.read_bytes()
    corpus = json.loads(original)
    reserved = paper_ids(args.exclude)
    rows = []
    for paper in sorted(corpus, key=key):
        if paper_key(paper) in reserved:
            continue
        rows.extend(from_paper(paper, corpus[paper], args.split))
        if len(rows) == args.papers * 2:
            break
    if not rows:
        raise ValueError("没有找到与历史论文隔离且通过原文验证的样本")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "pairs.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as dest:
        for row in sorted(rows, key=lambda row: key(row["id"])):
            dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "release": "QASPER v0.3",
        "split": args.split,
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "pair_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "excluded_papers": len(reserved),
        "rows": len(rows),
        "papers": len(rows) // 2,
        "requested_papers": args.papers,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
