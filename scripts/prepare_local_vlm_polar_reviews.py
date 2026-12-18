"""用论文研究者的是非题和原文构造同题反向复核，对照复核时是否复述问题。"""

import argparse
import json
from pathlib import Path

from scripts.local_vlm_passages import PassageAnswer, expand_answer, make_input, polar_review_wording
from scripts.prepare_local_vlm_data import jsonl, make_review, paper_key, write_split
from scripts.prepare_local_vlm_passage_packets import freeze, sha


def reviews(row, form):
    query = row["payload"]["question"]
    sources = row["payload"]["sources"]
    _, binding = make_input(row["payload"], row["images"])
    counter = expand_answer(
        PassageAnswer.model_validate(row["rejected_for_preference_training_only"]), sources, binding
    )
    verdict = row["provenance"]["author_consensus"]
    expected = {"yes": "Yes", "no": "No", "missing": None}[verdict]
    original = row["target"]["claims"]
    if bool(expected) != bool(original) or len(counter.claims) != 1:
        raise ValueError("参考答案与研究者标注不一致")
    counter_claim = counter.claims[0].model_dump()
    pairs = [("insufficient", counter_claim)]
    if expected:
        if len(original) != 1 or original[0]["text"] != expected or counter_claim["text"] == expected:
            raise ValueError("同题的两个结论缺少相反标注")
        original_refs = [(r["source_id"], r["quote"].strip()) for r in original[0]["references"]]
        counter_refs = [(r["source_id"], r["quote"].strip()) for r in counter_claim["references"]]
        if original_refs != counter_refs:
            raise ValueError("同题正反结论的原文引用不同")
        pairs = [("supported", original[0]), ("contradicted", counter_claim)]
    for status, claim in pairs:
        word = claim["text"]
        refs = {r["source_id"] for r in claim["references"]}
        sample = make_review(
            row, [{**claim, "text": polar_review_wording(query, word, form)}], refs, status, status
        )
        sample["provenance"] = {
            "question_id": row["provenance"]["question_id"],
            "author_consensus": verdict,
            "answer_word": word,
            "constructed_counterexample": status != "supported",
        }
        yield sample


def build(args):
    inputs = {split: args.source / split / "samples.jsonl" for split in ("train", "dev")}
    papers = {split: {paper_key(row["paper_id"]) for row in jsonl(path)} for split, path in inputs.items()}
    if papers["train"] & papers["dev"]:
        raise ValueError("训练和验证论文重叠")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("请使用空的实验目录，以保留已冻结的数据")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for form in ("bare", "explicit"):
        for split, path in inputs.items():
            rows = jsonl(path)
            samples = [review for row in rows for review in reviews(row, form)]
            src = args.out / f"{split}-{form}.jsonl"
            write_split(src, [*rows, *samples] if split == "train" else samples)
            dest = args.out / f"{split}-{form}"
            freeze(
                argparse.Namespace(
                    inputs=[src],
                    exclude=[inputs["dev" if split == "train" else "train"]],
                    quarantine=[],
                    evaluation=split == "dev",
                    out=dest,
                    omit_named_page_check=False,
                    omit_chart_measurements=False,
                    omit_table_cells=False,
                )
            )
            frozen = json.loads((dest / "manifest.json").read_bytes())
            if frozen["unrepresentable_train_ids"] or frozen["rows"] != len(samples) + (
                len(rows) if split == "train" else 0
            ):
                raise ValueError("冻结时样本数发生变化")
            manifest[f"{split}-{form}"] = {
                "papers": len(papers[split]),
                "review_rows": len(samples),
                "generation_rows": len(rows) if split == "train" else 0,
                "sha256": frozen["sample_sha256"],
                "parent_sha256": sha(path),
            }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
