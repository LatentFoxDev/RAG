"""用同一张原表、答案和原文引行比较研究者公开的众包问句与按行列构造的查表问句。"""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from scripts.local_vlm_passages import answer_labels, make_input
from scripts.prepare_local_vlm_data import stable_key, validate_answer

RELEASE = "7c9ca7cc1ccd75fe4be0255b44be63f7b566761005f4ee6ce67e51c129d8b085"
PREFIX = "WikiTableQuestions/"
ORIGIN = "https://github.com/ppasupat/WikiTableQuestions/releases/tag/v1.0.2"


def build_table(raw):
    text = raw.decode("utf-8")
    lines = text.splitlines()
    if not 4 <= len(lines) <= 23 or len(text) > 3900 or any(not 8 <= len(x) <= 350 for x in lines):
        return None
    rows = [line.split("\t") for line in lines]
    headers = rows[0]
    if (
        not 2 <= len(headers) <= 12
        or len(set(h.casefold() for h in headers)) != len(headers)
        or any(not h or len(h) > 60 for h in headers)
        or len(set(lines)) != len(lines)
        or any(len(row) != len(headers) for row in rows)
        or "\\" in text
    ):
        return None
    return text, lines, rows


def aligned(record, table):
    text, lines, rows = table
    q, value = record["utterance"].strip(), record["targetValue"].strip()
    if (
        not 10 <= len(q) <= 260
        or not 1 <= len(value) <= 72
        or "|" in value
        or "\\" in q + value
        or re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", q, re.I)
    ):
        return None
    found = [
        (i, j)
        for i, row in enumerate(rows[1:], 1)
        for j, c in enumerate(row)
        if c.casefold().strip() == value.casefold()
    ]
    if len(found) != 1:
        return None
    i, j = found[0]
    for key, label in enumerate(rows[i]):
        if (
            key == j
            or not 2 <= len(label) <= 55
            or value.casefold() in label.casefold()
            or sum(other[key].casefold() == label.casefold() for other in rows[1:]) != 1
        ):
            continue
        control = (
            f"What does the '{rows[0][j]}' column report for the entry whose '{rows[0][key]}' is '{label}'?"
        )
        if value.casefold() not in control.casefold():
            return q, control, rows[i][j], lines[i], i, j
    return None


def build_split(z, split, limit, banned):
    if split == "test":
        source_name = PREFIX + "data/pristine-unseen-tables.tsv"
    elif split in ("train", "dev"):
        source_name = PREFIX + "data/random-split-1-" + split + ".tsv"
    else:
        raise ValueError("未知的 WikiTableQuestions 数据划分")
    records = list(csv.DictReader(io.StringIO(z.read(source_name).decode("utf-8")), delimiter="\t"))
    groups = {}
    for item in records:
        groups.setdefault(item["context"], []).append(item)
    selected, frozen, stats = {"natural": [], "lookup": []}, set(), Counter()
    for name in sorted(groups, key=lambda x: stable_key("wtq-v28-tables/" + x)):
        if not re.fullmatch(r"csv/\d+-csv/\d+\.csv", name):
            raise ValueError("输入表格路径不属于官方发布目录")
        path = name.removesuffix(".csv") + ".tsv"
        raw = z.read(PREFIX + path)
        sig = hashlib.sha256(raw).hexdigest()
        if sig in banned or sig in frozen:
            continue
        table = build_table(raw)
        if table is None:
            continue
        for item in sorted(groups[name], key=lambda v: stable_key("wtq-v28-qa/" + v["id"])):
            matched = aligned(item, table)
            if not matched:
                continue
            natural, lookup, ans, quote, i, j = matched
            pid = "wtq-" + sig
            source = {
                "source_id": "T1",
                "kind": "chunk",
                "document_id": pid,
                "chunk_id": pid + "-table",
                "locator": path,
                "source_scope": "WikiTableQuestions 官方原表存档",
                "title": "Wikipedia table",
                "text": table[0],
                "table_tsv_sha256": sig,
            }
            target = {
                "status": "answerable",
                "claims": [{"text": ans, "references": [{"source_id": "T1", "quote": quote}]}],
            }
            if not validate_answer(target, [source], []):
                continue
            for arm, question in (("natural", natural), ("lookup", lookup)):
                payload = {"question": question, "sources": [source]}
                _, bound = make_input(payload, [])
                if not answer_labels(target, [source], bound):
                    raise ValueError("原始行引用未能完整绑定")
                selected[arm].append(
                    {
                        "id": "wtq-v28:" + item["id"],
                        "paper_id": pid,
                        "origin": "wikitable-" + arm,
                        "task": "answer",
                        "payload": payload,
                        "images": {},
                        "target": target,
                        "provenance": {
                            "dataset_version": "1.0.2",
                            "split": split,
                            "context_file": path,
                            "official_question_id": item["id"],
                            "table_sha256": sig,
                            "header_index_zero": j,
                            "data_row_one": i,
                            "supervision": "published answer uniquely present in this row",
                            "question_source": "crowdsourced original"
                            if arm == "natural"
                            else "programmatic lookup",
                        },
                    }
                )
            frozen.add(sig)
            stats["tables"] += 1
            break
        if len(frozen) == limit:
            break
    return selected, frozen, {"split_file": source_name, "split_source_tables": len(groups), **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train", type=int, default=224)
    parser.add_argument("--dev", type=int, default=48)
    args = parser.parse_args()
    sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if sha != RELEASE:
        raise ValueError("输入与上述实验固定的官方 1.0.2 压缩包指纹不符")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"release": ORIGIN, "archive_sha256": sha, "license": "CC-BY-SA-4.0", "splits": {}}
    with zipfile.ZipFile(args.archive) as z:
        used = set()
        for split, limit in (("train", args.train), ("dev", args.dev)):
            selected, keys, stats = build_split(z, split, limit, used)
            if len(keys) != limit:
                raise ValueError(f"{split} 可核验表数不足：{len(keys)}")
            used.update(keys)
            folder = args.out / split
            folder.mkdir()
            for arm, rows in selected.items():
                file = folder / (arm + ".jsonl")
                with file.open("x", encoding="utf-8", newline="\n") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats[arm + "_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            manifest["splits"][split] = stats
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
