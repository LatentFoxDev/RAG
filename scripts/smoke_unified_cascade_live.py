"""Run the real two-reranker PDF chain in an isolated temporary project."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8910/v1")
    parser.add_argument("--text-url", default="http://127.0.0.1:18895")
    parser.add_argument("--qwen-url", default="http://127.0.0.1:18894")
    args = parser.parse_args()
    token = SecretStr(args.token_file.read_text(encoding="utf-8").strip())
    data_dir = Path(tempfile.mkdtemp(prefix="research-agent-cascade-smoke-"))
    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        model_name="",
        model_api_key=SecretStr(""),
        model_allow_no_key=False,
        embedding_base_url=args.embedding_url,
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2@e8f8c211",
        embedding_api_key=SecretStr("local-unused"),
        cross_encoder_url=args.text_url,
        cross_encoder_token=token,
        multimodal_reranker_url=args.qwen_url,
        multimodal_reranker_token=token,
        visual_device="cuda",
        colsmol_adapter_dir=str(ROOT / "models/colsmol-500m-local-0aaa9726"),
        colsmol_base_dir=str(ROOT / "models/colsmol-base-650243e9"),
    )
    app = create_app(settings)
    started = time.perf_counter()
    with TestClient(app) as client:
        project = client.post("/api/projects", json={"title": "隔离测试", "question": "检索论文信息"})
        project.raise_for_status()
        pid = project.json()["id"]
        with args.pdf.open("rb") as stream:
            upload = client.post(
                f"/api/projects/{pid}/documents/upload",
                files={"file": (args.pdf.name, stream, "application/pdf")},
            )
        upload.raise_for_status()
        search = client.post(
            f"/api/projects/{pid}/retrieve/unified",
            json={
                "query": "How does the position of relevant evidence affect long-context language models?",
                "limit": 3,
            },
        )
        search.raise_for_status()
        result = search.json()
    trace = result["trace"]
    if not (
        trace["text_rerank"]["status"] == "completed"
        and trace["visual_used"]
        and trace["multimodal_rerank"]["status"] == "completed"
        and trace["multimodal_rerank"]["page_candidates"] > 0
        and result["results"]
    ):
        raise ValueError(f"真实 PDF 的统一检索未完成所有预期步骤：{trace}")
    print(
        json.dumps(
            {
                "status": "passed",
                "fixture": "existing PDF in isolated temporary project",
                "temporary_data_dir": str(data_dir),
                "results": len(result["results"]),
                "text_rerank": trace["text_rerank"],
                "visual_used": trace["visual_used"],
                "multimodal_rerank": trace["multimodal_rerank"],
                "multi_round_status": trace["multi_round"]["status"],
                "seconds": round(time.perf_counter() - started, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
