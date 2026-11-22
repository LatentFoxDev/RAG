"""Post-hoc representation geometry probe; labels are not used."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_late_chunking import Encoder, prepare_paper
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def geometry(bundle, dataset_dir, model_path, experiment, output, paper_limit):
    import torch

    summary, corpus, _, _ = load_bundle(bundle, dataset_dir)
    protocol = read_json(experiment / "protocol.json")
    result = read_json(experiment / "summary.json")
    if (
        summary["split"] != "dev"
        or protocol["split"] != "dev"
        or paper_limit < 2
        or result["protocol_sha256"] != fingerprint(protocol)
        or protocol["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or protocol["implementation_sha256"]
        != digest(Path(__file__).with_name("qasper_late_chunking.py").read_bytes())
    ):
        raise ValueError("表示探针的实验身份不匹配")
    for name, sha in protocol["model_sha256"].items():
        if digest((model_path / name).read_bytes()) != sha:
            raise ValueError("表示探针模型身份不匹配")
    data = read_json(dataset_dir / "qasper-dev-v0.3.json")
    ids = sorted(data)[:paper_limit]
    output.mkdir(parents=True, exist_ok=False)
    configuration = dict(
        paper_selection="sorted_first_n_post_hoc",
        paper_ids=ids,
        source_protocol_sha256=fingerprint(protocol),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        metric="mean_pairwise_cosine_within_paper_separating_same_and_different_paragraph",
    )
    publish_new(output / "protocol.json", configuration)
    encoder = Encoder(model_path, protocol["window"], protocol["batch"])
    rows = []
    for n, pid in enumerate(ids, 1):
        chunks = [c for c in corpus.values() if c["document_id"] == pid]
        text, mapped = prepare_paper(pid, data[pid], chunks)
        plain, late = encoder.documents(text, mapped)
        matrices = {
            name: torch.stack([vectors[c["id"]] for c in chunks])
            for name, vectors in (("independent", plain), ("late_chunking", late))
        }
        groups = [c["paragraph_id"] for c in chunks]
        pairs = [(i, j) for i in range(len(chunks)) for j in range(i + 1, len(chunks))]
        same = [(i, j) for i, j in pairs if groups[i] == groups[j]]
        different = [(i, j) for i, j in pairs if groups[i] != groups[j]]
        values = {}
        for name, matrix in matrices.items():
            similarities = matrix @ matrix.T

            def mean(group):
                return sum(float(similarities[i, j]) for i, j in group) / len(group) if group else None

            values[name] = dict(same_paragraph=mean(same), different_paragraph=mean(different))
        rows.append(
            dict(
                paper_id=pid,
                chunks=len(chunks),
                same_pairs=len(same),
                different_pairs=len(different),
                methods=values,
            )
        )
        print(f"向量相似度探针 {n}/{len(ids)}", flush=True)
    aggregate = {}
    for category in ("same_paragraph", "different_paragraph"):
        valid = [r for r in rows if r["methods"]["independent"][category] is not None]
        aggregate[category] = dict(
            papers=len(valid),
            **{
                name: sum(r["methods"][name][category] for r in valid) / len(valid) if valid else None
                for name in ("independent", "late_chunking")
            },
        )
    result = dict(
        protocol_sha256=fingerprint(configuration),
        aggregate_paper_equal_weight=aggregate,
        per_paper=rows,
        limitations=[
            "开发集事后选取前 N 篇，描述向量几何，不是代表性样本或排序退步的因果证明。",
            "同段不同片段可能重叠；分段分别报告同段与不同段余弦。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="同论文向量相似度的事后探针")
    for name in ("bundle", "dataset-dir", "model-path", "experiment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--paper-limit", type=int, default=20)
    args = parser.parse_args()
    print(
        geometry(
            args.bundle, args.dataset_dir, args.model_path, args.experiment, args.output, args.paper_limit
        )["aggregate_paper_equal_weight"]
    )


if __name__ == "__main__":
    main()
