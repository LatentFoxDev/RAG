"""Generate label-free, frozen page candidates for fusion ablations.

Uses the exact captured text and visual routes. No gold labels, model calls or
production settings are read. Method parameters are explicit, not tuned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from research_agent.retrieval import tokenize
from research_agent.unified_retrieval import fuse_results

RRF_K = 60


def weighted_rrf(fused: list[dict], text_weight: float, visual_weight: float) -> list[dict]:
    if any(not math.isfinite(x) or x <= 0 for x in (text_weight, visual_weight)):
        raise ValueError("RRF 权重必须为有限正数")
    rows = []
    for item in fused:
        ranks = item["ranks"]
        score = sum(
            weight / (RRF_K + ranks[name])
            for name, weight in (("text", text_weight), ("visual", visual_weight))
            if name in ranks
        )
        rows.append({**item, "original_rrf_score": item["score"], "score": score})
    return sorted(rows, key=lambda item: (-item["score"], item["id"]))


def reserve_one_per_single_route(fused: list[dict], limit: int = 20) -> list[dict]:
    reserved = set()
    for name in ("text", "visual"):
        item = next((r for r in fused if set(r["ranks"]) == {name}), None)
        if item:
            reserved.add(item["id"])
    if limit < len(reserved):
        raise ValueError("候选预算小于保留条数")
    chosen = set(reserved)
    for item in fused:
        if len(chosen) >= limit:
            break
        chosen.add(item["id"])
    return [item for item in fused if item["id"] in chosen][:limit]


def mmr_rank(fused: list[dict], limit: int = 20, relevance_weight: float = 0.8) -> list[dict]:
    """RRF relevance min-max normalised within query; Jaccard over page text.

    Blank text has no redundancy penalty. This simple text-only diversity proxy
    does not establish semantic complementarity or visual content differences.
    """
    if not 0 <= relevance_weight <= 1 or limit < 1:
        raise ValueError("无效 MMR 参数")
    if not fused:
        return []
    scores = [float(item["score"]) for item in fused]
    low, high = min(scores), max(scores)
    rel = [(score - low) / (high - low) if high > low else 1.0 for score in scores]
    words = [set(tokenize(item.get("quote") or item.get("text") or "")) for item in fused]
    order = []
    remaining = set(range(len(fused)))
    while remaining and len(order) < limit:

        def value(i):
            diversity = max(
                (
                    len(words[i] & words[j]) / len(words[i] | words[j]) if words[i] and words[j] else 0
                    for j in order
                ),
                default=0.0,
            )
            return relevance_weight * rel[i] - (1 - relevance_weight) * diversity

        best = min(remaining, key=lambda i: (-value(i), i))
        order.append(best)
        remaining.remove(best)
    return [fused[i] for i in order]


def build_variants(text: list[dict], pages: list[dict], visual: list[dict]) -> dict[str, list[dict]]:
    fused = fuse_results(text, pages, visual, [], limit=200)
    if len({row["id"] for row in fused}) != len(fused):
        raise ValueError("融合候选重复")
    return {
        "rrf20": fused[:20],
        "rrf40": fused[:40],
        "weighted_visual_2_text_1_top20": weighted_rrf(fused, 1.0, 2.0)[:20],
        "reserve_one_per_route_top20": reserve_one_per_single_route(fused),
        "mmr_text_jaccard_08_top20": mmr_rank(fused),
    }


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _rows(path: Path) -> dict[int, dict]:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["query_id"]
            if qid in result:
                raise ValueError("问题编号重复")
            result[qid] = row
    return result


def run(input_dir: Path, output_dir: Path) -> None:
    names = ("pages.json", "text-candidates.jsonl", "visual-candidates.jsonl")
    inputs = {name: input_dir / name for name in names}
    pages = json.loads(inputs["pages.json"].read_text(encoding="utf-8"))
    texts, visuals = _rows(inputs[names[1]]), _rows(inputs[names[2]])
    if not texts or set(texts) != set(visuals):
        raise ValueError("两路问题集合为空或不一致")
    output_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "purpose": "candidate generation only; no labels or Qwen calls",
        "input_sha256": {name: _sha(path) for name, path in inputs.items()},
        "implementation_sha256": _sha(Path(__file__)),
        "parameters": {
            "rrf_k": RRF_K,
            "weighted_text": 1,
            "weighted_visual": 2,
            "singleton_per_route": 1,
            "mmr_relevance_weight": 0.8,
            "mmr_similarity": "Jaccard on quote or first 1200 chars page text",
        },
        "warning": "fixed illustrative hyperparameters; not validation-selected; no accuracy claims",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "candidates.jsonl").open("x", encoding="utf-8") as stream:
        for qid in sorted(texts):
            variants = build_variants(texts[qid]["bge"], pages, visuals[qid]["raw"])
            stream.write(
                json.dumps({"query_id": qid, "variants": variants}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )
    print(f"冻结 {len(texts)} 个问题，每项保留页面、片段、原始排名和可重排输入", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
