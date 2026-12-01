"""Download the pre-specified research-PDF evaluation sample into a new directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.learning.openragbench_sample import base_id, digest, prepare

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-dir", type=Path, help="复用此前下载并校验过的 PDF，不覆盖旧数据")
    args = parser.parse_args()
    dataset = ROOT / "data/datasets/qasper-v0.3"
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    excluded = set()
    for split in ("train", "dev", "test"):
        raw = (dataset / f"qasper-{split}-v0.3.json").read_bytes()
        if digest(raw) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"QASPER {split} 身份不一致")
        excluded.update(base_id(pid) for pid in json.loads(raw))
    spiqa = json.loads(
        (ROOT / "artifacts/spiqa-domain-subset-20261102-v2/plan.json").read_text(encoding="utf-8")
    )
    excluded.update(base_id(row["paper_id"]) for rows in spiqa.values() for row in rows)
    result = prepare(ROOT / "data/datasets/open-ragbench-63f6b052", args.output, excluded, args.reuse_dir)
    print(
        json.dumps(
            {
                "status": "sample_frozen",
                "documents": len(result["documents"]),
                "queries": result["query_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
