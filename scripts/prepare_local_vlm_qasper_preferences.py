"""在真实科研是非题上固定有依据的答案、相反答案与研究者一致认定的缺证例。"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from research_agent.evidence import normalize
from research_agent.retrieval import rank_chunks
from scripts.local_vlm_passages import answer_labels, make_input
from scripts.prepare_local_vlm_data import INSUFFICIENT, jsonl, paper_key, stable_key, validate_answer

POLAR = re.compile(r"^(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|should)\b", re.I)


def original_paragraphs(paper):
    seen = set()
    result = []
    for section in paper["full_text"]:
        for i, body in enumerate(section["paragraphs"]):
            key = normalize(body or "")
            if not 30 <= len(body or "") <= 1400 or key in seen:
                continue
            seen.add(key)
            result.append(
                {
                    "id": str(len(result)),
                    "document_id": "article",
                    "title": section["section_name"] or "",
                    "text": body,
                    "locator": f"{section['section_name']}，原文第 {i + 1} 段",
                }
            )
    return result


def choices(documents, banned):
    groups = defaultdict(list)
    for paper_id, paper in documents.items():
        if paper_key(paper_id) in banned:
            continue
        paras = original_paragraphs(paper)
        if len(paras) < 3:
            continue
        texts = {normalize(p["text"]): p["id"] for p in paras}
        for qa in paper["qas"]:
            q = qa["question"].strip()
            records = qa["answers"]
            if not POLAR.search(q) or not 8 <= len(q) <= 270 or not records:
                continue
            if all(a["answer"].get("unanswerable") is True for a in records):
                group, supporting, annotation = "missing", None, None
            else:
                votes = {a["answer"].get("yes_no") for a in records}
                if len(votes) != 1 or None in votes or any(a["answer"].get("unanswerable") for a in records):
                    continue
                chosen = next(
                    (
                        a
                        for a in records
                        if len(a["answer"]["evidence"]) == 1
                        and normalize(a["answer"]["evidence"][0] or "") in texts
                    ),
                    None,
                )
                if chosen is None:
                    continue
                group = "yes" if next(iter(votes)) else "no"
                supporting = texts[normalize(chosen["answer"]["evidence"][0])]
                annotation = chosen.get("annotation_id")
            groups[group].append((paper_id, qa["question_id"], q, supporting, annotation, group))
    for values in groups.values():
        values.sort(key=lambda t: stable_key("scientific-polar-v33/" + t[1]))
    return groups


def assemble(paper, item):
    pid, qid, query, gold, annotation, group = item
    pool = original_paragraphs(paper)
    ranked = rank_chunks(query, pool, limit=min(100, len(pool)))
    indexes = list(dict.fromkeys([*[r["id"] for r in ranked], *(r["id"] for r in pool)]))
    selected = ([gold] + [n for n in indexes if n != gold][:2]) if gold is not None else indexes[:3]
    original = {p["id"]: p for p in pool}
    sources, gold_sid, first_ranked_sid = [], None, None
    for j, index in enumerate(sorted(selected, key=lambda n: stable_key(qid + "/" + n)), 1):
        body = original[index]["text"]
        sha = hashlib.sha256(body.encode()).hexdigest()
        sid = "T" + str(j)
        sources.append(
            {
                "source_id": sid,
                "kind": "chunk",
                "document_id": pid,
                "chunk_id": pid + "-" + sha,
                "title": paper["title"],
                "text": body,
                "paragraph_sha256": sha,
                "locator": original[index]["locator"],
                "source_scope": "QASPER 官方全文原段",
            }
        )
        if index == gold:
            gold_sid = sid
        if index == indexes[0]:
            first_ranked_sid = sid
    sid = gold_sid or first_ranked_sid
    paragraph = next(s["text"] for s in sources if s["source_id"] == sid)

    def claim(value):
        return {
            "status": "answerable",
            "claims": [{"text": value, "references": [{"source_id": sid, "quote": paragraph}]}],
        }

    if group == "missing":
        chosen = INSUFFICIENT
        rejected = claim("Yes" if int(stable_key(qid)[-2:], 16) % 2 else "No")
    else:
        chosen = claim("Yes" if group == "yes" else "No")
        rejected = claim("No" if group == "yes" else "Yes")
    payload = {"question": query, "sources": sources}
    _, binding = make_input(payload, {})
    if not validate_answer(chosen, sources, []) or not validate_answer(rejected, sources, []):
        raise ValueError("真实答案或对照的引用无法绑定到提供的原文")
    alternative = answer_labels(rejected, sources, binding)
    if not alternative or not answer_labels(chosen, sources, binding):
        raise ValueError("偏好对的原文证据编号验证失败")
    return {
        "id": "qasper-polar-v33:" + qid,
        "origin": "qasper-polar-" + group,
        "paper_id": pid,
        "task": "answer",
        "payload": payload,
        "images": {},
        "target": chosen,
        "rejected_for_preference_training_only": alternative,
        "provenance": {
            "question_id": qid,
            "raw_question": query,
            "author_annotation": annotation,
            "author_consensus": group,
            "rejected_origin": "程序构造的反向答案，仅用于偏好实验",
        },
    }


def select(groups, limit, missing_limit):
    selected, used, counts = [], set(), Counter()
    limits = {"yes": limit, "no": limit, "missing": missing_limit}
    for _ in range(max(limits.values())):
        for key in ("no", "yes", "missing"):
            if counts[key] == limits[key]:
                continue
            item = next((r for r in groups[key] if paper_key(r[0]) not in used), None)
            if item:
                selected.append(item)
                used.add(paper_key(item[0]))
                counts[key] += 1
    balanced = min(counts["yes"], counts["no"])
    emitted = Counter()
    result = []
    for item in selected:
        key = item[-1]
        if key == "missing" or emitted[key] < balanced:
            result.append(item)
            emitted[key] += 1
    return result, dict(emitted)


def build(args):
    banned = {paper_key(r["paper_id"]) for p in args.exclude for r in jsonl(p)}
    previous_train = {paper_key(r["paper_id"]) for p in args.previous_train for r in jsonl(p)}
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {
        "source": "https://huggingface.co/datasets/allenai/qasper",
        "excluded_evaluation_papers": len(banned),
        "excluded_previous_training_papers_for_dev": len(previous_train),
        "splits": {},
    }
    for split, limit, missing_limit in (("dev", 14, 14), ("train", 48, 40)):
        file = getattr(args, split)
        data = json.loads(file.read_bytes())
        groups = choices(data, banned | (previous_train if split == "dev" else set()))
        selected, counts = select(groups, limit, missing_limit)
        if not counts.get("yes") or not counts.get("no") or not counts.get("missing"):
            raise ValueError(f"{split} 的独立论文不足以检验三个类别")
        banned.update(paper_key(r[0]) for r in selected)
        folder = args.out / split
        folder.mkdir()
        dest = folder / "samples.jsonl"
        with dest.open("x", encoding="utf-8", newline="\n") as out:
            for item in selected:
                out.write(
                    json.dumps(assemble(data[item[0]], item), ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
        meta["splits"][split] = {
            "categories": counts,
            "unique_papers": len(selected),
            "official_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "sample_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "dev", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--previous-train", type=Path, action="append", default=[])
    build(parser.parse_args())
