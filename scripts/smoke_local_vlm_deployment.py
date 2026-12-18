from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings


def main():
    parser = argparse.ArgumentParser(description="在隔离数据库中检查真实本地模型从 PDF 检索批次回答")
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--expect", default="")
    parser.add_argument("--require-fused-rerank", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.pdf.read_bytes()
    result = {}
    with TemporaryDirectory(prefix="local-answer-check-", dir=args.out.parent) as tmp:
        settings = Settings(
            _env_file=None,
            data_dir=Path(tmp),
            model_name="",
            local_answer_base_url=args.url,
            local_answer_model_name=args.model,
            model_timeout=180,
        )
        with TestClient(create_app(settings)) as client:
            settings_status = client.get("/api/settings").json()
            assert settings_status["answer_model_configured"] and not settings_status["model_configured"]
            pid = client.post(
                "/api/projects", json={"title": "真实论文部署验证", "question": args.question}
            ).json()["id"]
            upload = client.post(
                f"/api/projects/{pid}/documents/upload",
                files={"file": (args.pdf.name, raw, "application/pdf")},
            )
            upload.raise_for_status()
            doc_id = upload.json()["id"]
            search = client.post(
                f"/api/projects/{pid}/retrieve/unified", json={"query": args.question, "limit": 4}
            )
            search.raise_for_status()
            retrieved = search.json()
            retrieval_trace = retrieved["trace"]
            fusion_verified = (
                retrieval_trace["text_semantic_configured"]
                and retrieval_trace["visual_used"]
                and retrieval_trace["multimodal_rerank"]["status"] == "completed"
                and retrieval_trace["multimodal_rerank"]["page_candidates"] > 0
            )
            started = time.monotonic()
            reply = client.post(
                f"/api/projects/{pid}/answer-from-retrieval", json={"snapshot_id": retrieved["snapshot_id"]}
            )
            status = reply.status_code
            result = {
                "data_isolation": "temporary database",
                "pdf": args.pdf.name,
                "pdf_sha256": hashlib.sha256(raw).hexdigest(),
                "question": args.question,
                "expected_fragment": args.expect,
                "retrieved": retrieved,
                "fused_rerank_verified": fusion_verified,
                "response_status": status,
                "response": reply.json(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
            if status == 200:
                answer = reply.json()
                trace = answer["answer_trace"]
                result["snapshot_reused"] = (
                    trace["retrieval_reused"]
                    and trace["retrieval"] == retrieved["trace"]
                    and answer["snapshot_id"] == retrieved["snapshot_id"]
                )
                result["model_matches"] = trace["model"] == args.model
                result["stored_source_matches"] = all(
                    source["document_id"] == doc_id for source in answer["used_sources"]
                )
                page_sources = [source for source in answer["used_sources"] if source["kind"] == "page_image"]
                result["has_real_images"] = 0 < trace["image_count"] == len(page_sources) and all(
                    source["pdf_sha256"] == result["pdf_sha256"] for source in page_sources
                )
                result["expected_fragment_found"] = (
                    bool(args.expect) and args.expect.casefold() in answer["answer"].casefold()
                )
                refs = answer.get("visual_references", [])
                result["page_references_verified"] = [
                    client.get(
                        f"/api/projects/{pid}/documents/{doc_id}/pages/{ref['page_number']}/image",
                        params={"pdf_sha256": ref["pdf_sha256"], "image_sha256": ref["image_sha256"]},
                    ).status_code
                    == 200
                    for ref in refs
                ]
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    if result["response_status"] != 200:
        raise SystemExit(f"本地模型调用未完成，见 {args.out}")
    print(
        f"{result['response_status']} {result['elapsed_seconds']}s "
        f"images={result['response']['answer_trace']['image_count']} "
        f"verification={result['response']['verification']['status']} "
        f"snapshot_reused={result['snapshot_reused']} "
        f"expected_fragment_found={result['expected_fragment_found']}"
    )
    if not all(
        result[key]
        for key in ("snapshot_reused", "model_matches", "stored_source_matches", "has_real_images")
    ):
        raise SystemExit("部署接线校验失败。")
    if args.require_fused_rerank and not result["fused_rerank_verified"]:
        raise SystemExit(f"图文融合重排未完整通过，见 {args.out}")


if __name__ == "__main__":
    main()
