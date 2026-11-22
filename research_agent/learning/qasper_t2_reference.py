"""Freeze a deterministic sample from the pinned C-MTEB T2Reranking development pool."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .qasper_domain_data import stable_int, text_key
from .qasper_hybrid_ce_study import sha256_file

SOURCE_SHA = "ceaf1ba1a4777dbb7aecad86fb8aa9cae7a678af6d711d5529c238e89bb6adff"
REVISION = "76631901a18387f85eaa53e5450019b87ad58ef9"


def build(source: Path, output: Path, *, limit: int = 200) -> dict:
    import pyarrow.parquet as parquet

    if limit < 1 or sha256_file(source) != SOURCE_SHA:
        raise ValueError("中文数据大小或来源哈希不一致")
    rows = parquet.read_table(source).to_pylist()
    counts = Counter(text_key(row["query"]) for row in rows if isinstance(row.get("query"), str))
    skipped, eligible = Counter(), []
    for row in rows:
        query = row.get("query")
        if not isinstance(query, str) or not query.strip() or counts[text_key(query)] != 1:
            skipped["empty_or_duplicate_query"] += 1
            continue
        positives = {
            text_key(text): text
            for text in (row.get("positive") or [])
            if isinstance(text, str) and text.strip()
        }
        negatives = {
            text_key(text): text
            for text in (row.get("negative") or [])
            if isinstance(text, str) and text.strip()
        }
        ambiguous = set(positives) & set(negatives)
        for key in ambiguous:
            positives.pop(key)
            negatives.pop(key)
        if not positives or not negatives:
            skipped["missing_distinct_positive_or_negative"] += 1
            continue
        qid = hashlib.sha256(text_key(query).encode("utf-8")).hexdigest()
        items = []
        for relevant, candidates in ((True, positives), (False, negatives)):
            for key, text in candidates.items():
                cid = hashlib.sha256(key.encode("utf-8")).hexdigest()
                items.append({"id": cid, "title": "", "text": text[:10000], "relevant": relevant})
        items.sort(key=lambda item: (stable_int("t2-candidate-order-v1", qid, item["id"]), item["id"]))
        eligible.append(
            {
                "query_id": qid,
                "query": query,
                "group_id": qid,
                "candidate_ids": [item["id"] for item in items],
                "positive_ids": sorted(item["id"] for item in items if item["relevant"]),
                "candidates": [{key: item[key] for key in ("id", "title", "text")} for item in items],
            }
        )
    if len(eligible) < limit:
        raise ValueError("中文数据中符合条件的问题不足")
    selected = sorted(
        eligible, key=lambda item: (stable_int("t2-query-sample-v1", item["query_id"]), item["query_id"])
    )[:limit]
    sizes = sorted(len(item["candidate_ids"]) for item in selected)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "candidates.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    protocol = {
        "source": f"C-MTEB/T2Reranking dev@{REVISION}; deterministic sample, model pretraining overlap unknown",
        "candidate_source": "all distinct source-provided labelled positives and negatives; deterministic label-independent ordering",
        "queries": len(selected),
        "groups": len(selected),
        "source_queries": len(rows),
        "candidate_count": sum(sizes),
        "candidate_min": sizes[0],
        "candidate_median": sizes[len(sizes) // 2],
        "candidate_max": sizes[-1],
        "source_sha256": SOURCE_SHA,
        "candidate_sha256": sha256_file(path),
        "excluded": dict(skipped),
        "limitations": [
            "来源是中文通用网页相关性数据，不是科研论文。",
            "来源正负标签可能不完整或有误；候选池由数据集给定，不测召回。",
            "无法排除基座预训练已见过此基准；问题间来源依赖未知。",
            "每段最多取前 10000 字符，模型随后最多读取 512 token。",
        ],
    }
    with (output / "protocol.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(protocol, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, limit=args.limit), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
