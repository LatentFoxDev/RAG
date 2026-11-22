"""Verify shared-score rerank results against frozen pools and annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import LocalTokenizer, budget_select, coverage, digest
from research_agent.learning.qasper_fusion_rerank import METHODS, rank_subsets
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def audit(bundle, dataset_dir, fusion, rerank, tokenizer_path, output):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(rerank / "protocol.json"), read_json(rerank / "summary.json")
    fconf = read_json(fusion / "protocol.json")
    if (
        summary["split"] != "dev"
        or report["protocol_sha256"] != fingerprint(protocol)
        or protocol["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or protocol["fusion_summary_sha256"] != digest((fusion / "summary.json").read_bytes())
        or report["per_query_sha256"] != digest((rerank / "per-query.json").read_bytes())
    ):
        raise ValueError("重排产物身份不一致")
    tok = LocalTokenizer(tokenizer_path, 128)
    if tok.identity != protocol["tokenizer"]:
        raise ValueError("预算 tokenizer 身份不一致")
    records = read_json(rerank / "per-query.json")
    indexed = {r["query_id"]: r for r in records}
    if len(indexed) != len(records) or set(indexed) != {q["query_id"] for q in queries}:
        raise ValueError("问题集合不完整")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for p in raw.values() for q in p["qas"]}
    papers, score_hashes = {}, {}
    counts = {
        name: {kind: {field: 0 for field in ("paragraph", "highlight")} for kind in ("top8", "context")}
        for name in METHODS
    }
    total_pairs, truncated = 0, 0
    for q in queries:
        pid, qid = q["paper_id"], q["query_id"]
        if pid not in papers:
            source = read_json(fusion / "papers" / f"{digest(pid.encode())}.json")
            if source["paper_id"] != pid or source["protocol_sha256"] != fingerprint(fconf):
                raise ValueError("融合源文件身份错误")
            papers[pid] = {x["query_id"]: x for x in source["queries"]}
        r = indexed[qid]
        source_ranks = papers[pid][qid]["rankings"]
        pools = {
            "bm25": [c["chunk_id"] for c in q["candidates"]],
            **{k: source_ranks[k] for k in METHODS[1:]},
        }
        if (
            r["paper_id"] != pid
            or r["candidates"] != pools
            or r["eligible"] != q["eligible_for_primary_summary"]
        ):
            raise ValueError("候选池或资格发生变化")
        union = sorted({cid for ids in pools.values() for cid in ids})
        if any(cid not in corpus or corpus[cid]["document_id"] != pid for cid in union):
            raise ValueError("存在跨论文候选")
        pairs = [(q["question"], corpus[cid]["title"] + "\n" + corpus[cid]["text"]) for cid in union]
        path = rerank / "scores" / f"{digest(qid.encode())}.json"
        score_hashes[path.name] = digest(path.read_bytes())
        saved = read_json(path)
        expected = fingerprint(dict(query_id=qid, pairs=pairs, pools=pools, protocol=fingerprint(protocol)))
        if saved["query_id"] != qid or saved["input_sha256"] != expected or saved["pair_count"] != len(pairs):
            raise ValueError("共享分数与输入不匹配")
        total_pairs += saved["pair_count"]
        truncated += saved["truncated_pairs"]
        ranked = rank_subsets(pools, saved["scores"])
        if r["ranked"] != {name: ids[:8] for name, ids in ranked.items()}:
            raise ValueError("分数与排序不一致")
        hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
        if r["highlight_eligible"] != (q["eligible_for_primary_summary"] and bool(hrefs)):
            raise ValueError("高亮资格不一致")
        for name, ids in ranked.items():
            top = [corpus[c] for c in ids[:8]]
            selected, _, used = budget_select(top, 2048, tok.count)
            original = r["metrics"][name]
            if (
                original["selected_ids"] != [c["id"] for c in selected]
                or original["context_budget_units_used"] != used
            ):
                raise ValueError("上下文预算结果不一致")
            for kind, chunks in (("top8", top), ("context", selected)):
                for field, actual, eligible in (
                    ("paragraph", coverage(q["reference_sets"], chunks, paragraphs[pid]), r["eligible"]),
                    (
                        "highlight",
                        highlight_coverage(hrefs, chunks, paragraphs[pid]),
                        r["highlight_eligible"],
                    ),
                ):
                    if original[kind][field] != actual:
                        raise ValueError("逐题证据覆盖不一致")
                    counts[name][kind][field] += int(eligible and actual["complete_any"])
    if (
        counts != report["counts"]
        or total_pairs != report["pair_count"]
        or truncated != report["truncated_pairs"]
    ):
        raise ValueError("汇总计数不一致")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        questions=len(queries),
        pairs=total_pairs,
        truncated_pairs=truncated,
        summary_sha256=digest((rerank / "summary.json").read_bytes()),
        score_file_sha256=score_hashes,
        checks=["frozen_pool_identity", "shared_score_ranking", "budget", "annotation_coverage", "counts"],
        limitations=["未重新运行 CrossEncoder 推理或人工确认支持关系。"],
        implementation_sha256=digest(Path(__file__).read_bytes()),
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="共同重排逐题结果核验")
    for name in ("bundle", "dataset-dir", "fusion", "rerank", "tokenizer-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.bundle, args.dataset_dir, args.fusion, args.rerank, args.tokenizer_path, args.output)
    print({k: result[k] for k in ("status", "questions", "pairs", "truncated_pairs")})


if __name__ == "__main__":
    main()
