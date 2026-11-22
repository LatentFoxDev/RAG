"""Compare saved CPU and GPU CrossEncoder scores on the same BM25 pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import load_bundle, publish_new, read_json
from research_agent.learning.qasper_select import load_scores


def check(bundle, dataset_dir, cpu, gpu, gpu_audit, output):
    summary, corpus, queries, _ = load_bundle(bundle, dataset_dir)
    verified = read_json(gpu_audit / "verification.json")
    if verified["status"] != "passed" or verified["summary_sha256"] != digest(
        (gpu / "summary.json").read_bytes()
    ):
        raise ValueError("GPU 重排结果缺少匹配的核验记录")
    old, _ = load_scores(cpu, bundle, summary, corpus, queries)
    pairs, changed_top8, max_abs_difference, over_threshold = 0, 0, 0.0, 0
    for q in queries:
        qid = q["query_id"]
        path = gpu / "scores" / f"{digest(qid.encode())}.json"
        if verified["score_file_sha256"].get(path.name) != digest(path.read_bytes()):
            raise ValueError("GPU 分数文件与核验指纹不一致")
        scores = read_json(path)["scores"]
        previous = old[qid]
        for row in previous:
            diff = abs(row["score"] - scores[row["chunk_id"]])
            pairs += 1
            max_abs_difference = max(max_abs_difference, diff)
            over_threshold += diff > 0.001
        order = sorted((r["chunk_id"] for r in previous), key=lambda cid: (-scores[cid], cid))
        changed_top8 += order[:8] != [r["chunk_id"] for r in previous[:8]]
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        questions=len(queries),
        pairs=pairs,
        max_abs_score_difference=max_abs_difference,
        differences_above_0_001=over_threshold,
        questions_with_changed_top8_order=changed_top8,
        cpu_summary_sha256=digest((cpu / "summary.json").read_bytes()),
        gpu_summary_sha256=digest((gpu / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitation="已有同一模型 CPU/GPU 浮点结果一致性检查，不是跨硬件逐位可复现保证。",
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="检查 CPU 与 GPU 的相同候选分数")
    for name in ("bundle", "dataset-dir", "cpu", "gpu", "gpu-audit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.bundle, args.dataset_dir, args.cpu, args.gpu, args.gpu_audit, args.output)
    print(
        {
            k: result[k]
            for k in ("questions", "pairs", "max_abs_score_difference", "questions_with_changed_top8_order")
        }
    )


if __name__ == "__main__":
    main()
