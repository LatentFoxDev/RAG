"""固定题目和内容，配对测试证据顺序与来源编号。只写新目录。"""

import argparse
import copy
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

SEED = 20261214
DIGEST = "abb3b21b86fb7e03056c8fa2b04a6c1056d906556021db077df7963e0f9aeff3"
IDS = tuple(f"P{i}" for i in range(1, 9))


def permutations(rows):
    """每种题型中原 P1 均衡分散到其余七个位置，每个候选都换位。"""
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["origin"]].append(r["id"])
    orders = {}
    for ids in by_type.values():
        rng.shuffle(ids)
        destinations = list(IDS[1:])
        rng.shuffle(destinations)
        for i, key in enumerate(ids):
            dest = destinations[i % len(destinations)]
            tail = [sid for sid in IDS if sid != dest]
            while True:
                rng.shuffle(tail)
                mapping = dict(zip(IDS, [dest, *tail], strict=True))
                if all(s != t for s, t in mapping.items()):
                    orders[key] = mapping
                    break
    return orders


def reorder(row, mapping, keep_ids=False):
    sources = {s["source_id"]: s for s in row["payload"]["sources"]}
    if (
        tuple(sources) != IDS
        or tuple(row["images"]) != IDS
        or len(row["payload"]["sources"]) != 8
        or set(mapping) != set(IDS)
        or set(mapping.values()) != set(IDS)
    ):
        raise ValueError(row["id"])
    reverse = {v: k for k, v in mapping.items()}
    ordered = [reverse[p] for p in IDS]
    rename = {k: k for k in IDS} if keep_ids else mapping
    result = copy.deepcopy(row)
    result["images"] = {rename[k]: row["images"][k] for k in ordered}
    result["payload"]["sources"] = [{**sources[k], "source_id": rename[k]} for k in ordered]
    for claim in result["target"].get("claims", []):
        for ref in claim["references"]:
            ref["source_id"] = rename[ref["source_id"]]
    result["gold_source_groups"] = [[rename[k] for k in g] for g in row["gold_source_groups"]]
    if keep_ids:
        if result["target"] != row["target"] or result["gold_source_groups"] != row["gold_source_groups"]:
            raise ValueError("保号对照的引用变化")
    elif mapping != {k: k for k in IDS}:
        # 验证逆置换后题目、原页、文字、引用全部还原。
        if restore(result, reverse) != row:
            raise ValueError("置换不可逆")
    return result


def restore(result, reverse):
    old = copy.deepcopy(result)
    for src in old["payload"]["sources"]:
        src["source_id"] = reverse[src["source_id"]]
    old["payload"]["sources"].sort(key=lambda s: IDS.index(s["source_id"]))
    old["images"] = {reverse[k]: v for k, v in old["images"].items()}
    for claim in old["target"].get("claims", []):
        for ref in claim["references"]:
            ref["source_id"] = reverse[ref["source_id"]]
    old["gold_source_groups"] = [[reverse[x] for x in g] for g in old["gold_source_groups"]]
    return old


def prepare(path, dest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("评估集指纹不符")
    rows = [json.loads(line) for line in raw.splitlines()]
    orders = permutations(rows)
    if len(orders) != len(rows) or len(rows) != 60:
        raise ValueError("题号或总数有误")
    dest.mkdir()
    copied = {}
    manifest = dict(seed=SEED, original=DIGEST, old_to_new=orders, files={})
    for keep, name in ((False, "shuffle"), (True, "fixed")):
        saved = dest / (name + ".jsonl")
        with saved.open("x", encoding="utf-8", newline="\n") as out:
            for r in rows:
                if keep and r["origin"] not in ("figure", "table"):
                    continue
                row = reorder(r, orders[r["id"]], keep)
                for s in row["payload"]["sources"]:
                    rel = Path(row["images"][s["source_id"]])
                    if (
                        len(rel.parts) != 2
                        or rel.parts[0] != "pages"
                        or not (path.parent / rel).resolve().is_relative_to(path.parent.resolve())
                    ):
                        raise ValueError("图片路径有误")
                    if rel not in copied:
                        (dest / rel).parent.mkdir(exist_ok=True)
                        shutil.copyfile(path.parent / rel, dest / rel)
                        copied[rel] = hashlib.sha256((dest / rel).read_bytes()).hexdigest()
                    if copied[rel] != s["image_sha256"]:
                        raise ValueError("图文不匹配")
                print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)
        manifest["files"][name] = hashlib.sha256(saved.read_bytes()).hexdigest()
    with (dest / "mapping.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f, indent=2)
    print(len(rows), len(copied), manifest["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.path, args.dest)
