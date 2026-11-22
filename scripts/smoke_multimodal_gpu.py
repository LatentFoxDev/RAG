"""Real local-model integration smoke test; uses temporary data only."""

from __future__ import annotations

import argparse
import base64
import os
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from research_agent.api import create_app
from research_agent.config import ROOT, Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker-dir", default="", help="可选的本地多模态重排模型目录")
    parser.add_argument("--reranker-url", default="", help="可选的 SSH 隧道重排服务地址（仅回环地址）")
    args = parser.parse_args()
    raw = BytesIO()
    canvas = Canvas(raw, pagesize=(400, 400))
    for color, text in (("red", "red diagram"), ("blue", "blue diagram")):
        canvas.setFillColor(color)
        canvas.rect(0, 0, 400, 400, fill=1, stroke=0)
        canvas.setFillColor("white")
        canvas.drawString(50, 360, text)
        canvas.showPage()
    canvas.save()
    query_image = BytesIO()
    Image.new("RGB", (50, 50), "red").save(query_image, "PNG")
    with tempfile.TemporaryDirectory(prefix="research-agent-multimodal-") as temporary:
        settings = Settings(
            _env_file=None,
            data_dir=Path(temporary),
            visual_model_dir=str(ROOT / "models" / "siglip2-base-patch16-512-a89f5c50"),
            colsmol_adapter_dir=str(ROOT / "models" / "colsmol-500m-local-0aaa9726"),
            colsmol_base_dir=str(ROOT / "models" / "colsmol-base-650243e9"),
            visual_device="cuda",
            multimodal_reranker_path=args.reranker_dir,
            multimodal_reranker_url=args.reranker_url,
            multimodal_reranker_token=os.environ.get("RESEARCH_TEST_RERANKER_TOKEN", ""),
        )
        with TestClient(create_app(settings)) as client:
            project = client.post("/api/projects", json={"title": "GPU 临时测试", "question": "图文检索"})
            assert project.status_code == 201
            pid = project.json()["id"]
            uploaded = client.post(
                f"/api/projects/{pid}/documents/upload",
                files={"file": ("synthetic.pdf", raw.getvalue(), "application/pdf")},
            )
            assert uploaded.status_code == 201
            document_id = uploaded.json()["id"]
            root = f"/api/projects/{pid}/multimodal"
            indexed = client.post(f"{root}/index/{document_id}")
            assert indexed.status_code == 200, indexed.text
            assert indexed.json()["indexed_now"] == 2
            resumed = client.post(f"{root}/index/{document_id}")
            assert resumed.status_code == 200 and resumed.json()["already_indexed"] == 2
            query = client.post(
                f"{root}/retrieve",
                json={"query": "red diagram", "mode": "hybrid", "limit": 2},
            )
            assert query.status_code == 200, query.text
            assert query.json()["trace"]["channels"] == ["lexical", "text_to_image"]
            image_query = client.post(
                f"{root}/retrieve",
                json={"image_base64": base64.b64encode(query_image.getvalue()).decode(), "mode": "visual"},
            )
            assert image_query.status_code == 200, image_query.text
            assert image_query.json()["trace"]["channels"] == ["image_to_image"]
            late_index = client.post(f"{root}/colsmol/index/{document_id}")
            assert late_index.status_code == 200, late_index.text
            assert late_index.json()["indexed_now"] == 2
            late_repeat = client.post(f"{root}/colsmol/index/{document_id}")
            assert late_repeat.status_code == 200 and late_repeat.json()["already_indexed"] == 2
            late = client.post(f"{root}/retrieve", json={"query": "red diagram", "mode": "colsmol"})
            assert late.status_code == 200, late.text
            assert late.json()["trace"]["channels"] == ["colsmol"] and len(late.json()["results"]) == 2
            # Padded document vectors must not beat real negative similarities.
            q = np.zeros((2, 128), dtype=np.float32)
            q[0, 0] = q[1, 1] = 1
            a = np.zeros((1, 128), dtype=np.float32)
            a[0, :2] = -1
            b = np.repeat(a, 2, axis=0)
            assert np.allclose(client.app.state.colsmol_encoder.maxsim(q, [a, b]), [-2, -2])
            page = client.get(f"/api/projects/{pid}/documents/{document_id}/pages/1/image")
            assert page.status_code == 200 and page.headers["content-type"] == "image/png"
            if args.reranker_dir or args.reranker_url:
                unified = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red diagram"})
                assert unified.status_code == 200, unified.text
                trace = unified.json()["trace"]["multimodal_rerank"]
                assert trace["status"] == "completed" and trace["page_candidates"] == 2, unified.text
                assert all("rerank_score" in item for item in unified.json()["results"])
                assert unified.json()["trace"]["multimodal_rerank_remote"] == bool(args.reranker_url)
                print("多模态重排已处理临时 PDF 页面；此检查不评估排序质量。")
            print("CUDA 双模型索引、MaxSim、图文融合、以图搜页、原页预览与索引复用通过；数据使用临时目录。")


if __name__ == "__main__":
    main()
