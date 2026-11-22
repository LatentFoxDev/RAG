"""Verify saved fusion rankings against explicit normalized vector arithmetic on GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_late_chunking import Encoder, prepare_paper
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def probe(bundle, dataset_dir, model_path, baseline, experiment, output, papers):
    import torch
    import torch.nn.functional as F

    summary, corpus, queries, _ = load_bundle(bundle, dataset_dir)
    base = read_json(baseline / "protocol.json")
    conf, result = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    if (
        summary["split"] != "dev"
        or result["protocol_sha256"] != fingerprint(conf)
        or conf["source_protocol_sha256"] != fingerprint(base)
        or conf["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or base["implementation_sha256"]
        != digest(Path(__file__).with_name("qasper_late_chunking.py").read_bytes())
    ):
        raise ValueError("探针与冻结实验身份不一致")
    for name, sha in base["model_sha256"].items():
        if digest((model_path / name).read_bytes()) != sha:
            raise ValueError("模型文件身份不一致")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    selected_papers = sorted(raw)[:papers]
    if not 1 <= papers <= len(raw):
        raise ValueError("论文数量无效")
    encoder = Encoder(model_path, base["window"], base["batch"])
    checked, mismatches = 0, []
    for pid in selected_papers:
        chunks = [c for c in corpus.values() if c["document_id"] == pid]
        qs = [q for q in queries if q["paper_id"] == pid]
        text, mapped = prepare_paper(pid, raw[pid], chunks)
        av, bv = encoder.documents(text, mapped)
        questions = encoder.questions(qs)
        ids = [c["id"] for c in chunks]
        a, b = (torch.stack([v[cid] for cid in ids]) for v in (av, bv))
        mixed = F.normalize(0.5 * a + 0.5 * b, p=2, dim=1)
        saved = read_json(experiment / "papers" / f"{digest(pid.encode())}.json")
        indexed = {r["query_id"]: r for r in saved["queries"]}
        for q in qs:
            scores = (mixed @ questions[q["query_id"]]).tolist()
            direct = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:50]]
            if direct != indexed[q["query_id"]]["rankings"]["0.5"]:
                mismatches.append(q["query_id"])
            checked += 1
    if mismatches:
        raise ValueError(f"显式归一化向量与已保存排名不一致：{mismatches}")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        papers=selected_papers,
        questions=checked,
        mismatches=mismatches,
        experiment_summary_sha256=digest((experiment / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitation="选取固定前几篇做计算核对，不是独立性能测试。",
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="真实 GPU 向量融合数值核验")
    for name in ("bundle", "dataset-dir", "model-path", "baseline", "experiment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--papers", type=int, default=5)
    args = parser.parse_args()
    result = probe(
        args.bundle,
        args.dataset_dir,
        args.model_path,
        args.baseline,
        args.experiment,
        args.output,
        args.papers,
    )
    print({"status": result["status"], "papers": len(result["papers"]), "questions": result["questions"]})


if __name__ == "__main__":
    main()
