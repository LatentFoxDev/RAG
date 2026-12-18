"""从 CMRC 2018 官方文本与人工字符区间生成中文可答、同文撤证和异文撤证样本。"""

import argparse
import hashlib
import json
from pathlib import Path

from research_agent.evidence import normalize
from research_agent.retrieval import tokenize
from scripts.local_vlm_passages import intervals
from scripts.prepare_local_vlm_data import INSUFFICIENT, stable_key, validate_answer


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def title_key(title):
    return "".join(title.casefold().split())


def passages(article):
    result = []
    for para in article["paragraphs"]:
        context = para["context"]
        for start, end in intervals(context):
            if 12 <= end - start <= 420:
                result.append((para["id"], start, end, context[start:end]))
    return result


def article_examples(article, options):
    title = article["title"]
    for para in article["paragraphs"]:
        raw = para["context"]
        for qa in sorted(para["qas"], key=lambda q: stable_key(q["id"])):
            q = qa["question"].strip()
            answers = {a["text"].strip() for a in qa["answers"] if a["text"].strip()}
            if not q or not answers or any(a in q or a in title for a in answers):
                continue
            for entry in qa["answers"]:
                a, pos = entry["text"], entry["answer_start"]
                if not 2 <= len(a) <= 68 or a != a.strip() or raw[pos : pos + len(a)] != a:
                    continue
                hit = next(
                    (p for p in options if p[0] == para["id"] and p[1] <= pos and pos + len(a) <= p[2]), None
                )
                if hit is None:
                    continue
                wrong = [p for p in options if p[3] != hit[3] and all(x not in p[3] for x in answers)]
                terms = set(tokenize(q))
                wrong.sort(key=lambda p: (-len(terms & set(tokenize(p[3]))), stable_key(q + p[3])))
                if len({normalize(p[3]) for p in wrong}) < 3:
                    continue
                unique = list({p[3]: p for p in reversed(wrong)}.values())[::-1]
                return qa, a, pos, hit, unique[:3], answers
    return None


def build(args):
    src = json.loads(args.input.read_bytes())["data"]
    excluded = json.loads(args.exclude.read_bytes())["data"]
    reserved_titles = {title_key(r["title"]) for r in excluded}
    reserved_contexts = {digest(normalize(p["context"])) for r in excluded for p in r["paragraphs"]}
    selected = []
    seen = set()
    for art in sorted(src, key=lambda a: stable_key("cmrc-v24/" + a["id"])):
        title = title_key(art["title"])
        if (
            not title
            or title in seen
            or title in reserved_titles
            or any(digest(normalize(p["context"])) in reserved_contexts for p in art["paragraphs"])
        ):
            continue
        if item := article_examples(art, passages(art)):
            selected.append((art, item))
            seen.add(title)
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise ValueError(f"只有 {len(selected)} 个独立词条通过原始字符位置检查")
    args.out.mkdir(parents=True, exist_ok=False)
    arms = {"within": [], "foreign": []}
    for index, (art, (qa, answer, start, gold, wrong, aliases)) in enumerate(selected):
        alt_art, alt = next(
            (b, p)
            for step in range(1, len(selected))
            for b, other in [selected[(index + step) % len(selected)]]
            for p in other[4]
            if all(a not in p[3] and a not in b["title"] for a in aliases)
        )
        document = "cmrc2018-" + digest(title_key(art["title"]))[:24]
        query_id = qa["id"]
        slot = int(stable_key(query_id)[0], 16) % 3
        for arm in arms:
            for positive in (True, False):
                core = (art, gold) if positive else (art, wrong[2]) if arm == "within" else (alt_art, alt)
                items = [(art, x) for x in wrong[:2]]
                items.insert(slot, core)
                sources = []
                for i, (paper, part) in enumerate(items, 1):
                    paragraph, left, right, sentence = part
                    sid = "T" + str(i)
                    sources.append(
                        {
                            "source_id": sid,
                            "kind": "chunk",
                            "document_id": "cmrc2018-" + digest(title_key(paper["title"]))[:24],
                            "chunk_id": f"cmrc2018:{paragraph}:{left}-{right}",
                            "locator": f"{paragraph} 字符 {left}–{right}",
                            "title": paper["title"],
                            "source_scope": "CMRC 2018 存档原文",
                            "text": sentence,
                        }
                    )
                if not positive and any(a in s["text"] or a in s["title"] for s in sources for a in aliases):
                    raise ValueError("撤去后仍能看见标注答案")
                target = (
                    {
                        "status": "answerable",
                        "claims": [
                            {
                                "text": answer,
                                "references": [{"source_id": "T" + str(slot + 1), "quote": gold[3]}],
                            }
                        ],
                    }
                    if positive
                    else INSUFFICIENT
                )
                if not validate_answer(target, sources, []):
                    raise ValueError("CMRC 人工标注未能绑定回原文")
                arms[arm].append(
                    {
                        "id": f"cmrc-v24:{query_id}:{'present' if positive else 'withdrawn'}",
                        "paper_id": document,
                        "origin": "cmrc2018-" + ("present" if positive else "withdrawn"),
                        "task": "answer",
                        "payload": {"question": qa["question"], "sources": sources, "history": []},
                        "images": {},
                        "target": target,
                        "provenance": {
                            "release": "CMRC 2018",
                            "license": "CC BY-SA 4.0",
                            "split": args.split,
                            "question_id": query_id,
                            "official_document_id": art["id"],
                            "annotated_paragraph": gold[0],
                            "annotated_char_start": start,
                            "annotated_char_end": start + len(answer),
                            "reference_answers": sorted(aliases),
                        },
                    }
                )
    hashes = {}
    for mode, rows in arms.items():
        file = args.out / (mode + ".jsonl")
        with file.open("x", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        hashes[mode] = hashlib.sha256(file.read_bytes()).hexdigest()
    summary = {
        "split": args.split,
        "articles": len(selected),
        "rows_per_arm": len(selected) * 2,
        "data_license": "CC BY-SA 4.0",
        "authors": "Cui et al., EMNLP-IJCNLP 2019",
        "source": "https://github.com/ymcui/cmrc2018/tree/master/squad-style-data",
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "excluded_split_sha256": hashlib.sha256(args.exclude.read_bytes()).hexdigest(),
        "sample_sha256": hashes,
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "exclude", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    args = parser.parse_args()
    if args.count < 2 or args.input.name != f"cmrc2018_{args.split}.json":
        parser.error("训练和开发需使用各自的官方文件且至少抽取两个词条")
    build(args)


if __name__ == "__main__":
    main()
