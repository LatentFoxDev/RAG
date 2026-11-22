"""Recheck downloaded study results, adapters, and paired comparisons without GPUs."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from research_agent.learning.qasper_domain_compare import compare as compare_text
from research_agent.learning.spiqa_compare import compare as compare_figures
from research_agent.learning.spiqa_study_data import load_study, sha256_file
from research_agent.learning.vidore_page_transfer import compare as compare_pages

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify() -> dict:
    qasper = ROOT / "artifacts/qasper-study-results-20261102-v1/qasper-domain-heldout-v1"
    bundle = ROOT / "artifacts/spiqa-study-results-20261102-v1"
    study = ROOT / "artifacts/spiqa-domain-subset-20261102-v2"
    _, identity = load_study(study, ROOT / "data/datasets/qasper-v0.3", verify_images=True)
    ablation = bundle / "spiqa-qwen8b-ablation-v2"
    protocol = read(ablation / "test-base-bf16-both/protocol.json")
    for key in ("plan_sha256", "protocol_sha256", "image_manifest_sha256"):
        if identity[key] != protocol["input"][key]:
            raise ValueError("本地图文数据与服务器测试身份不一致")
    for run, epoch, experiment in (("v1", 1, "test-pilot-bf16-both"), ("v2", 2, "test-tuned-bf16-both")):
        model = bundle / f"spiqa-qwen8b-qlora-train-{run}" / f"adapter-epoch{epoch}/adapter_model.safetensors"
        expected = read(ablation / experiment / "protocol.json")["adapter_sha256"]
        if sha256_file(model) != expected:
            raise ValueError("传回的适配器权重与测试使用的权重不一致")
    pages = bundle / "vidore-page-qwen8b-transfer-v1"
    with TemporaryDirectory(prefix="research-agent-rerank-audit-") as temp:
        target = Path(temp)
        text = compare_text(qasper / "eval-base", qasper / "eval-random", target / "text")
        saved_text = read(qasper / "compare-base-random/comparison.json")
        if text["paragraph"] != saved_text["paragraph"] or text["highlight"] != saved_text["highlight"]:
            raise ValueError("文字重排配对比较无法复现")
        figures = compare_figures(
            ablation / "test-base-bf16-both", ablation / "test-pilot-bf16-both", target / "figures"
        )
        saved_figures = read(ablation / "compare-pilot-bf16/comparison.json")
        if figures["paired_paper_bootstrap"] != saved_figures["paired_paper_bootstrap"]:
            raise ValueError("图表重排配对比较无法复现")
        page = compare_pages(pages / "pretrained", pages / "tuned", target / "pages")
        saved_page = read(pages / "compare-pretrained-tuned/comparison.json")
        if page != saved_page:
            raise ValueError("页面重排配对比较无法复现")
    return {
        "status": "passed",
        "spiqa_images_verified": identity["images"],
        "text_questions": text["questions"],
        "figure_questions": figures["before_summary"]["questions"],
        "page_questions": page["before"]["queries"],
        "adapters_verified": 2,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False))
