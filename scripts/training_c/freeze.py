"""校验三个来源、评估集隔离和每个引用。仅完整构造后才能写出 C 组。"""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from controlled import VisualAnswerOutput, _bind_claims

ROOT = Path.cwd()
OUT = ROOT / "training_c"
CONTROL = "3b2824007b5fe6797c4931a4a3b002fe019cc7ea27f3a07b3c24eb1105a8a877"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with Path(path).open(encoding="utf8") as f:
        for raw in f:
            yield json.loads(raw)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def paper_id(name):
    return re.sub(r"v\d+$", "", name)


def freeze(preview):
    real, swap = [json.loads(Path(f"{s}-status.json").read_bytes()) for s in ("real", "real-swaps")]
    require(real["finished"] == swap["finished"] and real["sha256"] == swap["source_sha256"], "真实检索快照不同步")
    if not preview:
        require(real["complete"] and swap["complete"] and real["questions"] == real["finished"] == 3000, "构造未完成")
    sources = [
        ("controlled/samples.jsonl", "controlled", CONTROL, 4900),
        ("real.jsonl", "real_top8", real["sha256"], real["counts"]["complete_pages"]),
        ("real-swaps.jsonl", "controlled_page_swap", swap["sha256"], sum(swap["variants"].values())),
    ]
    hold = list(read(os.environ["HOLD"]))
    forbidden = {paper_id(r["paper_id"]) for r in hold}
    papers = {r["paper"] for r in read("papers.jsonl")}
    require(len(hold) == 60 and not forbidden.intersection(map(paper_id, papers)), "评估论文泄漏")
    for row in read("controlled/audit.jsonl"):
        require(all(paper_id(e["paper_id"]) not in forbidden for e in row["evidence"]), row["id"])
    for row in read("real-audit.jsonl"):
        require(all(p in papers for p, _ in row["order"]), row["qid"])
    ids, images, full, accepted = set(), {}, set(), set()
    counts = Counter()
    name = "preview" if preview else "C16"
    dest = ROOT / f"{name}.jsonl"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as f:
        for file, origin, digest, n in sources:
            path = ROOT / file
            require(sha(path) == digest, file)
            for row in read(path):
                k = row["id"]
                qid = k.split("-")[0]
                require(k not in ids and row["task"] == "answer" and row["origin"] == origin, k)
                require(row["paper_id"] in papers, k)
                ids.add(k)
                if k.endswith("-full"):
                    full.add(qid)
                if origin == "real_top8":
                    require(qid in full and len(row["images"]) == 8, k)
                    accepted.add(qid)
                if origin == "controlled_page_swap":
                    require(qid in accepted, k)
                counts[origin] += 1
                evidence = row["payload"]["sources"]
                by_id = {s["source_id"]: s for s in evidence}
                require(len(by_id) == len(evidence), k)
                for sid, rel in row["images"].items():
                    p = (path.parent / rel).resolve(strict=True)
                    require(p.is_relative_to(path.parent), k)
                    if p not in images:
                        images[p] = sha(p)
                    require(images[p] == by_id[sid]["image_sha256"], k)
                    row["images"][sid] = str(p.relative_to(ROOT))
                target = VisualAnswerOutput.model_validate(row["target"])
                bound, _, _, bad = _bind_claims(target, evidence, list(row["images"].items()))
                require(not bad and len(bound) == len(target.claims), k)
                f.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            require(counts[origin] == n, file)
            print(origin, n, flush=True)
    require(len(full) == 3000 and len(accepted) == counts["real_top8"], "母题计数不符")
    meta = dict(preview=preview, rows=len(ids), counts=counts, images=len(images), sha256=sha(tmp),
                sources=sources, excluded=real["counts"].get("missing_annotated_page", 0),
                hold_sha256=sha(Path(os.environ["HOLD"])), hold_overlap=0)
    os.link(tmp, dest)
    tmp.unlink()
    with (OUT / f"{name}.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    freeze(sys.argv[1:] == ["--preview"])
