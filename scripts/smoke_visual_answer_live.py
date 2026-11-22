"""Run a real DeepSeek question through an isolated workbench with one public PDF.

Use --colsmol to add the local GPU visual index. No remote reranker is used.
"""

import argparse
import json
import threading
from time import perf_counter

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import ROOT, Settings
from research_agent.local_embeddings import MODEL_ID, create_server, load_model

OUT = ROOT / "artifacts" / "visual-answer-eval-20261104-v2"
PDFS = ROOT / "artifacts" / "visual-answer-eval-20261104-v1" / "pdfs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--colsmol", action="store_true")
    parser.add_argument("--embedding", action="store_true")
    args = parser.parse_args()
    suffix = "hybrid-colsmol" if args.colsmol and args.embedding else "colsmol" if args.colsmol else "text"
    destination = OUT / f"live-workbench-{suffix}-smoke.json"
    if destination.exists():
        raise RuntimeError("Refusing to overwrite prior smoke result")
    embedding_server = None
    embedding_thread = None
    embedding_url = ""
    if args.embedding:
        encoder = load_model(ROOT / "models/multilingual-minilm-e8f8c211", 4)
        embedding_server = create_server(0, encoder)
        embedding_thread = threading.Thread(target=embedding_server.serve_forever, daemon=True)
        embedding_thread.start()
        embedding_url = f"http://127.0.0.1:{embedding_server.server_port}/v1"
        print("Local MiniLM CPU embedding service ready.", flush=True)
    settings = Settings().model_copy(
        update={
            "data_dir": OUT / f"isolated-live-{suffix}",
            "embedding_model": MODEL_ID if args.embedding else "",
            "embedding_base_url": embedding_url,
            "ranker_path": "",
            "cross_encoder_path": "",
            "cross_encoder_url": "",
            "colsmol_adapter_dir": str(ROOT / "models/colsmol-500m-local-0aaa9726") if args.colsmol else "",
            "colsmol_base_dir": str(ROOT / "models/colsmol-base-650243e9") if args.colsmol else "",
            "visual_device": "cuda" if args.colsmol else "cpu",
            "multimodal_reranker_url": "",
            "multimodal_reranker_path": "",
            "model_name": "deepseek-flash",
            "visual_answer_model_name": "deepseek-flash",
        }
    )
    try:
        app = create_app(settings)
        run_request(app, destination, suffix, args)
    finally:
        if embedding_server is not None:
            embedding_server.shutdown()
            embedding_server.server_close()
            embedding_thread.join(timeout=5)


def run_request(app, destination, suffix, args):
    with TestClient(app) as client:
        project = client.post(
            "/api/projects", json={"title": "图表问答接口隔离验证", "question": "图表阅读"}
        ).json()["id"]
        raw = (PDFS / "2205.12393v4.pdf").read_bytes()
        uploaded = client.post(
            f"/api/projects/{project}/documents/upload",
            files={"file": ("2205.12393v4.pdf", raw, "application/pdf")},
        )
        uploaded.raise_for_status()
        print("PDF uploaded; starting retrieval and DeepSeek visual answering.", flush=True)
        start = perf_counter()
        response = client.post(
            f"/api/projects/{project}/chat",
            json={
                "message": "According to Figure 3, which emotion is most likely to be classified as positive?"
            },
        )
        elapsed = round(perf_counter() - start, 3)
        record = {
            "status": response.status_code,
            "elapsed_seconds": elapsed,
            "response": response.json(),
            "retrieval_setup": f"one PDF, {suffix}; no reranker",
        }
        with destination.open("x", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print("HTTP", response.status_code, "elapsed", elapsed, flush=True)
        if response.status_code == 200:
            result = response.json()
            print("answer", result["answer"][:400], flush=True)
            print("images", result["answer_trace"]["image_count"], flush=True)


if __name__ == "__main__":
    main()
