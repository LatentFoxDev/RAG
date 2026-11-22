"""End-to-end GPU evaluation on synthetic papers only; never train or score QASPER test."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

from research_agent.learning.qasper_final_holdout import run
from research_agent.learning.qasper_hybrid_ce_study import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="用虚构论文检查测试流程，不训练、不触碰真实测试集")
    for name in (
        "baseline-model",
        "other-model",
        "embedding-model",
        "reference",
        "tokenizer-json",
        "scratch",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.scratch.exists():
        raise ValueError("检查目录已存在，不覆盖")
    args.scratch.mkdir(parents=True)
    dataset = args.scratch / "synthetic-dataset"
    dataset.mkdir()
    text = "The synthetic trial reports a twelve percent improvement in a validation experiment."
    source = {
        "fixture-paper": {
            "title": "Synthetic fixture, not a research paper",
            "full_text": [{"section_name": "Results", "paragraphs": [text]}],
            "qas": [
                {
                    "question_id": "fixture-q1",
                    "question": "What improvement does the synthetic trial report?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "evidence": [text],
                                "highlighted_evidence": ["twelve percent improvement"],
                            }
                        }
                    ],
                }
            ],
        }
    }
    source_path = dataset / "qasper-test-v0.3.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps({"splits": {"test": {"sha256": sha256_file(source_path)}}}), encoding="utf-8"
    )
    audit = args.scratch / "synthetic-audit.json"
    audit.write_text(
        json.dumps({"candidate_papers": ["fixture-paper"], "excluded_papers": []}), encoding="utf-8"
    )
    manifest = args.scratch / "synthetic-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "qasper_test_papers_fixed_before_training",
                "dataset_sha256": sha256_file(source_path),
                "prior_use_audit_sha256": sha256_file(audit),
                "paper_ids": ["fixture-paper"],
                "excluded_papers": [],
                "caveats": ["Synthetic developer fixture, not QASPER or a trained model."],
            }
        ),
        encoding="utf-8",
    )
    import torch

    for kind in ("pretrained", "fine_tuned"):
        selected = args.baseline_model if kind == "pretrained" else args.other_model
        report = args.scratch / f"synthetic-training-report-{kind}.json"
        report.write_text(
            json.dumps(
                {
                    "fixture_only": True,
                    "selected_for_use": kind,
                    "selected_model": str(selected.resolve()),
                    "best_trained_model": str(args.other_model.resolve()),
                }
            ),
            encoding="utf-8",
        )
        result = run(
            SimpleNamespace(
                dataset_dir=dataset,
                manifest=manifest,
                audit=audit,
                training_report=report,
                baseline_model=args.baseline_model,
                embedding_model=args.embedding_model,
                tokenizer_json=args.tokenizer_json,
                reference=args.reference,
                output=args.scratch / f"synthetic-result-{kind}",
                batch_size=2,
                embedding_batch_size=2,
            )
        )
        if result["questions"] != 1 or result["paragraph"]["eligible"] != 1:
            raise ValueError("虚构论文端到端输出不完整")
        gc.collect()
        torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                "synthetic_data_only": True,
                "real_test_scored": False,
                "training_performed": False,
                "backward_performed": False,
                "optimizer_step_performed": False,
                "pretrained_and_distinct_checkpoint_paths_passed": True,
            }
        )
    )


if __name__ == "__main__":
    main()
