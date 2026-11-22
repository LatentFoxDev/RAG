"""Prepare only synthetic data for multi-GPU evaluation debugging; no training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.learning.qasper_hybrid_ce_study import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="只创建四卡调试用虚构论文，不训练")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-model", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.output / "synthetic-dataset"
    dataset.mkdir()
    source = {}
    for i in range(8):
        pid = f"synthetic-paper-{i}"
        text = f"Synthetic experiment {i} reports a measured improvement of {i + 1} percent."
        source[pid] = {
            "title": f"Synthetic paper {i}",
            "full_text": [{"section_name": "Results", "paragraphs": [text]}],
            "qas": [
                {
                    "question_id": f"synthetic-question-{i}",
                    "question": f"What did experiment {i} report?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "evidence": [text],
                                "highlighted_evidence": ["measured improvement"],
                            }
                        }
                    ],
                }
            ],
        }
    source_path = dataset / "qasper-test-v0.3.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps({"splits": {"test": {"sha256": sha256_file(source_path)}}}), encoding="utf-8"
    )
    audit = args.output / "synthetic-audit.json"
    audit.write_text(
        json.dumps({"candidate_papers": sorted(source), "excluded_papers": []}), encoding="utf-8"
    )
    manifest = {
        "kind": "qasper_test_papers_fixed_before_training",
        "dataset_sha256": sha256_file(source_path),
        "prior_use_audit_sha256": sha256_file(audit),
        "paper_ids": sorted(source),
        "excluded_papers": [],
        "caveats": ["Only synthetic data; not QASPER test and not an actual model-selection result."],
    }
    (args.output / "synthetic-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (args.output / "synthetic-training-report.json").write_text(
        json.dumps(
            {
                "fixture_only": True,
                "selected_for_use": "pretrained",
                "selected_model": str(args.baseline_model.resolve()),
            }
        ),
        encoding="utf-8",
    )
    print("SYNTHETIC_FIXTURE_READY: 8 papers; no test data scored, no training")


if __name__ == "__main__":
    main()
