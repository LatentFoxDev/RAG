"""Small paired oracle-page diagnostic, using real PDFs and the production answer functions.

The selected pages are supplied by the evaluator, so this does not measure retrieval.
Existing outputs are never overwritten. Requires an already configured DeepSeek key.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import ROOT, Settings
from research_agent.llm import ModelClient
from research_agent.visual_answer import answer_from_sources, prepare_sources

OUT = ROOT / "artifacts" / "visual-answer-eval-20261104-v2"
PDFS = ROOT / "artifacts" / "visual-answer-eval-20261104-v1" / "pdfs"
CASES = [
    {
        "id": "fi_lr",
        "paper": "2305.04582v2",
        "page": 15,
        "question": "What is the best learning rate for the Finnish language model?",
        "reference": "7e-6",
    },
    {
        "id": "nmd",
        "paper": "1911.03624v1",
        "page": 6,
        "question": "Which method achieves the highest NMD score according to Table 1?",
        "reference": "HR and NatSR both have mean 1.000",
    },
    {
        "id": "emotion",
        "paper": "2205.12393v4",
        "page": 7,
        "question": "According to Figure 3, which emotion is most likely to be classified as positive?",
        "reference": "grateful",
    },
    {
        "id": "naus",
        "paper": "2205.14521v1",
        "page": 12,
        "question": "According to Figure 3, how does NAUS performance change as training samples increase?",
        "reference": "increases and then saturates",
    },
    {
        "id": "utterances",
        "paper": "2110.01077v3",
        "page": 4,
        "question": "Which dataset in Table 1 has the most utterances?",
        "reference": "VoxCeleb2 Train",
    },
    {
        "id": "topk",
        "paper": "2203.13560v2",
        "page": 8,
        "question": "In Figure 5, which method performs better for top-k strategy accuracy, MSC or BlenderBot-Joint?",
        "reference": "MSC (the red curve; paper text calls the method MISC)",
    },
    {
        "id": "unanswerable",
        "paper": "2305.04582v2",
        "page": 15,
        "question": "What is the best learning rate for the Klingon language model? Only use this supplied page.",
        "reference": "insufficient on the supplied page",
    },
]


class RecordingModel:
    def __init__(self, model):
        self.model = model
        self.outputs = []

    async def structured(self, task, payload, schema, **kwargs):
        result = await self.model.structured(task, payload, schema, **kwargs)
        self.outputs.append({"schema": schema.__name__, "output": result.model_dump()})
        return result


async def run_cases(store, project, docids, settings, documents, out):
    semaphore = asyncio.Semaphore(3)

    async def run_one(case, mode):
        output = out / "results" / f"{case['id']}-{mode}.json"
        if output.exists():
            raise RuntimeError(f"Refusing to overwrite {output.name}")
        doc = docids[case["paper"]]
        candidates = [{"kind": "page", "id": f"{doc}:p{case['page']}"}]
        sources, images = prepare_sources(store, project, candidates, include_images=mode == "text_image")
        source = sources[0]
        recorder = RecordingModel(ModelClient(settings))
        started = perf_counter()
        async with semaphore:
            try:
                result = await answer_from_sources(recorder, case["question"], sources, images, documents)
                record = {
                    "case_id": case["id"],
                    "mode": mode,
                    "result": result,
                    "model_outputs": recorder.outputs,
                    "error": None,
                }
            except Exception as exc:
                record = {
                    "case_id": case["id"],
                    "mode": mode,
                    "error": type(exc).__name__,
                    "model_outputs": recorder.outputs,
                }
        record["elapsed_seconds_including_queue"] = round(perf_counter() - started, 3)
        record["source"] = {k: v for k, v in source.items() if k != "text"}
        record["source_text_sha256"] = hashlib.sha256(source["text"].encode()).hexdigest()
        with output.open("x", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print(case["id"], mode, "ok" if record["error"] is None else record["error"], flush=True)

    await asyncio.gather(*(run_one(case, mode) for case in CASES for mode in ("text", "text_image")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--pdf-dir", type=Path, default=PDFS)
    args = parser.parse_args()
    out, pdfs_dir = args.output_dir.resolve(), args.pdf_dir.resolve()
    (out / "results").mkdir(parents=True, exist_ok=True)
    plan = out / "plan.json"
    if plan.exists() or list((out / "results").iterdir()):
        raise RuntimeError("Experiment plan/results already exist; use a fresh experiment directory.")
    pdfs = {}
    for case in CASES:
        path = pdfs_dir / f"{case['paper']}.pdf"
        raw = path.read_bytes()
        pdfs[case["paper"]] = hashlib.sha256(raw).hexdigest()
    plan.write_text(
        json.dumps(
            {
                "cases": CASES,
                "pdf_sha256": pdfs,
                "selection": "purposive SPIQA validation questions; oracle page",
                "topk_label": "SPIQA answer conflicts with original figure/text; corrected before run",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    settings = Settings().model_copy(
        update={
            "data_dir": out / "isolated-data",
            "embedding_model": "",
            "embedding_base_url": "",
            "cross_encoder_url": "",
            "cross_encoder_path": "",
            "multimodal_reranker_url": "",
            "multimodal_reranker_path": "",
            "model_name": "deepseek-flash",
        }
    )
    if not settings.model_configured:
        raise RuntimeError("DeepSeek API is not configured")
    app = create_app(settings)
    with TestClient(app) as client:
        project = client.post(
            "/api/projects", json={"title": "视觉问答隔离评估", "question": "论文图表"}
        ).json()["id"]
        docids = {}
        for paper in pdfs:
            raw = (pdfs_dir / f"{paper}.pdf").read_bytes()
            response = client.post(
                f"/api/projects/{project}/documents/upload",
                files={"file": (f"{paper}.pdf", raw, "application/pdf")},
            )
            response.raise_for_status()
            docids[paper] = response.json()["id"]
        store = app.state.store
        asyncio.run(run_cases(store, project, docids, settings, store.list(project, "document"), out))


if __name__ == "__main__":
    main()
