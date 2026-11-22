"""Opt-in live-model smoke test on the locally prepared public QASPER sample.

Uses a fresh temporary database; never reads the user's workspace or changes the
dataset. Output is a new JSON file containing only public test questions and
aggregate verification details. API calls may incur fees; this is not a benchmark.
"""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient


class CountedModel(ModelClient):
    def __init__(self, settings):
        super().__init__(settings)
        self.calls = 0
        self.tokens = 0
        self.outputs = []

    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        def count_call():
            self.calls += 1
            if before_call:
                before_call()

        def count_usage(value):
            self.tokens += value
            if on_usage:
                on_usage(value)

        result = await super().structured(task, payload, schema, before_call=count_call, on_usage=count_usage)
        self.outputs.append({"schema": schema.__name__, "result": result.model_dump()})
        return result


def main():
    parser = argparse.ArgumentParser(description="使用已配置模型执行一次公开资料的真实接口检查，可能产生费用")
    parser.add_argument("--output", required=True, help="新的结果 JSON 文件，不覆盖已有文件")
    parser.add_argument("--research", action="store_true", help="额外运行一次真实调研，可能产生费用")
    parser.add_argument("--strategy", choices=("gap_driven", "query_driven", "never"), default="gap_driven")
    parser.add_argument("--max-followups", type=int, choices=range(4), default=1)
    parser.add_argument("--max-model-calls", type=int, choices=range(4, 41), default=6)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("输出文件已存在，请指定新路径")

    corpus = Path("artifacts/qasper-bm25-gomro324/dataset/corpus.jsonl")
    if not corpus.is_file():
        parser.error("缺少本项目已准备的 QASPER 语料，请先阅读现有实验说明")
    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row["document_id"] == "qasper:1604.02038"]
    if not selected:
        parser.error("未找到选定论文")
    title = selected[0]["title"]
    content = "\n\n".join(row["text"] for row in selected)
    question = "In the paper, which baseline topic models did the authors compare against?"
    with TemporaryDirectory(prefix="research-live-api-") as directory:
        settings = Settings(
            data_dir=Path(directory),
            api_token="",
            embedding_base_url="",
            embedding_model="",
            ranker_path="",
            cross_encoder_path="",
        )
        if not settings.model_configured:
            parser.error("主模型未配置")
        model = CountedModel(settings)
        app = create_app(settings, model)
        with TestClient(app) as client:
            project = client.post(
                "/api/projects", json={"title": "公开资料真实接口验证", "question": question}
            )
            project.raise_for_status()
            pid = project.json()["id"]
            document = client.post(
                f"/api/projects/{pid}/documents", json={"title": title, "content": content, "kind": "text"}
            )
            document.raise_for_status()
            response = client.post(f"/api/projects/{pid}/chat", json={"message": question})
            summary = {
                "schema_version": 1,
                "kind": "live_smoke_not_quality_benchmark",
                "source": "QASPER 1604.02038, existing local experiment dataset",
                "model": settings.model_name,
                "question": question,
                "http_status": response.status_code,
                "model_calls": model.calls,
                "provider_reported_tokens": model.tokens,
                "model_outputs_public_test_only": model.outputs,
            }
            if response.status_code == 200:
                result = response.json()
                chunks = {c["id"]: c for c in app.state.store.list(pid, "chunk")}
                citations = result["citations"]
                summary.update(
                    citation_count=len(citations),
                    all_quotes_in_stored_chunks=all(
                        citation["chunk_id"] in chunks
                        and citation["quote"] in chunks[citation["chunk_id"]]["text"]
                        for citation in citations
                    ),
                    verification=result["verification"]["status"],
                    answer_shown_as_supported=result["verification"]["status"] == "supported",
                )
            else:
                # The API sanitizes provider errors; do not save raw upstream response bodies.
                summary["error"] = response.json().get("detail", "请求未完成")
            if args.research:
                started = client.post(
                    f"/api/projects/{pid}/runs",
                    json={
                        "question": question,
                        "allow_web": False,
                        "max_sources": 4,
                        "max_model_calls": args.max_model_calls,
                        "followup_strategy": args.strategy,
                        "max_followups": args.max_followups,
                    },
                )
                started.raise_for_status()
                rid = started.json()["id"]
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    run = client.get(f"/api/projects/{pid}/runs/{rid}").json()
                    if run["status"] in {"completed", "failed", "paused", "cancelled"}:
                        break
                    time.sleep(0.5)
                else:
                    client.post(f"/api/projects/{pid}/runs/{rid}/cancel")
                    run = {"status": "timed_out", "stage": "unknown", "model_calls": 0}
                workspace = client.get(f"/api/projects/{pid}/workspace").json()
                claims = workspace.get("claims", [])
                chunks = {c["id"]: c for c in app.state.store.list(pid, "chunk")}
                references = [e for claim in claims for e in claim["evidence"]]
                summary["research"] = {
                    "status": run["status"],
                    "stage": run["stage"],
                    "followup_strategy": run.get("followup_strategy", "gap_driven"),
                    "max_followups": run.get("max_followups", 1),
                    "max_model_calls": args.max_model_calls,
                    "model_calls": run["model_calls"],
                    "error": run.get("error"),
                    "followup_decisions": run.get("followup_decisions", []),
                    "claim_count": len(claims),
                    "evidence_count": len(references),
                    "all_quotes_in_stored_chunks": bool(references)
                    and all(
                        e["chunk_id"] in chunks and e["quote"] in chunks[e["chunk_id"]]["text"]
                        for e in references
                    ),
                    "report_count": len(workspace.get("reports", [])),
                }
                summary["model_calls"] = model.calls
                summary["provider_reported_tokens"] = model.tokens
    with output.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "model_outputs_public_test_only"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
