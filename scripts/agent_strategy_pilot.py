"""Small live strategy pilot on one fixed public QASPER paper, not a benchmark.

Each run uses an isolated temporary database and a fresh project. Requires the
existing model configuration and incurs provider charges. Outputs contain public
paper content, model outputs and metadata, never credentials.
"""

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
from scripts.live_model_smoke import CountedModel

SOURCE = Path("artifacts/qasper-bm25-gomro324/dataset/corpus.jsonl")
PAPER = "qasper:1604.02038"
QUESTIONS = (
    ("bc8526d4805e2554adb2e9c01736d3f3a3b19895", "What baselines did they compare with?"),
    ("a0fd0c0fe042ad045b8d5095c81643ef3a352b81", "Which tasks are explored in this paper?"),
)
STRATEGIES = ("never", "gap_driven", "query_driven")


def write_new(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def run_once(
    title: str,
    content: str,
    question: str,
    strategy: str,
    max_model_calls: int,
    max_output_tokens: int | None,
) -> dict:
    with TemporaryDirectory(prefix="research-agent-pilot-") as temporary:
        settings = Settings(
            data_dir=Path(temporary),
            api_token="",
            embedding_base_url="",
            embedding_model="",
            ranker_path="",
            cross_encoder_path="",
            **({"model_max_tokens": max_output_tokens} if max_output_tokens is not None else {}),
        )
        if not settings.model_configured:
            raise ValueError("主模型未配置")
        model = CountedModel(settings)
        app = create_app(settings, model)
        with TestClient(app) as client:
            response = client.post("/api/projects", json={"title": "公开论文策略试验", "question": question})
            response.raise_for_status()
            pid = response.json()["id"]
            response = client.post(
                f"/api/projects/{pid}/documents", json={"title": title, "content": content, "kind": "text"}
            )
            response.raise_for_status()
            start = time.monotonic()
            response = client.post(
                f"/api/projects/{pid}/runs",
                json={
                    "question": question,
                    "allow_web": False,
                    "max_sources": 4,
                    "max_model_calls": max_model_calls,
                    "followup_strategy": strategy,
                },
            )
            response.raise_for_status()
            rid = response.json()["id"]
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                response = client.get(f"/api/projects/{pid}/runs/{rid}")
                response.raise_for_status()
                run = response.json()
                if run["status"] in {"completed", "failed", "paused", "cancelled"}:
                    break
                time.sleep(0.5)
            else:
                response = client.post(f"/api/projects/{pid}/runs/{rid}/cancel")
                response.raise_for_status()
                run = response.json()
            elapsed = time.monotonic() - start
            response = client.get(f"/api/projects/{pid}/workspace")
            response.raise_for_status()
            workspace = response.json()
            claims = workspace.get("claims", [])
            chunks = {chunk["id"]: chunk for chunk in app.state.store.list(pid, "chunk")}
            evidence = [item for claim in claims for item in claim.get("evidence", [])]
            return {
                "model": settings.model_name,
                "question": question,
                "strategy": strategy,
                "status": run["status"],
                "error": run.get("error"),
                "actual_model_calls": model.calls,
                "provider_reported_tokens": model.tokens if model.tokens else None,
                "elapsed_seconds": round(elapsed, 3),
                "followup_decisions": run.get("followup_decisions", []),
                "events": run.get("events", []),
                "claims": claims,
                "reports": workspace.get("reports", []),
                "evidence_count": len(evidence),
                "all_quotes_in_stored_chunks": bool(evidence)
                and all(
                    item.get("chunk_id") in chunks
                    and bool(item.get("quote"))
                    and item.get("quote", "") in chunks[item["chunk_id"]]["text"]
                    for item in evidence
                ),
                "model_outputs_public_test_only": model.outputs,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="固定公开论文的 Agent 策略小样本试验，会产生模型费用")
    parser.add_argument("--output", required=True, help="新结果目录；禁止覆盖")
    parser.add_argument("--resume", action="store_true", help="核对原协议后仅运行尚未保存的条件")
    parser.add_argument("--max-model-calls", type=int, choices=range(4, 41), default=6)
    parser.add_argument("--max-output-tokens", type=int, help="覆盖每次模型请求的输出上限")
    parser.add_argument("--question-index", type=int, choices=range(1, len(QUESTIONS) + 1))
    args = parser.parse_args()
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row["document_id"] == PAPER]
    if not selected or len({row["title"] for row in selected}) != 1:
        parser.error("固定论文缺失或标题不一致")
    source_queries = {
        row["query_id"]: row["query"]
        for row in (
            json.loads(line)
            for line in (SOURCE.parent / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    if any(source_queries.get(qid) != question for qid, question in QUESTIONS):
        parser.error("固定问题与 QASPER 样本不一致")
    title = selected[0]["title"]
    content = "\n\n".join(row["text"] for row in selected)
    settings = Settings(**({"model_max_tokens": args.max_output_tokens} if args.max_output_tokens else {}))
    if not settings.model_configured:
        parser.error("主模型未配置")
    output = Path(args.output)
    selected_questions = [
        (index, qid, question)
        for index, (qid, question) in enumerate(QUESTIONS, start=1)
        if args.question_index is None or args.question_index == index
    ]
    protocol = {
        "kind": "live_small_pilot_not_quality_benchmark",
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "document_id": PAPER,
        "title": title,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "model": settings.model_name,
        "max_output_tokens": settings.model_max_tokens,
        "json_mode": settings.model_json_mode,
        "workflow_sha256": hashlib.sha256(Path("research_agent/workflow.py").read_bytes()).hexdigest(),
        "model_adapter_sha256": hashlib.sha256(Path("research_agent/llm.py").read_bytes()).hexdigest(),
        "questions": [{"id": qid, "text": question} for _, qid, question in selected_questions],
        "strategies": list(STRATEGIES),
        "allow_web": False,
        "retrieval": "bm25; embedding and learned reranker disabled",
        "max_sources": 4,
        "max_model_calls_per_run": args.max_model_calls,
        "repetitions_per_condition": 1,
        "notes": [
            "每次运行使用独立临时数据库及相同文本；耗时包括排队和服务波动。",
            "温度由服务端默认决定；模型和外部状态可能变化，相同配置不保证输出一致。",
            "引文原文匹配不等于事实得到支持；没有人工事实标注，不计算事实覆盖率。",
            f"{len(selected_questions)} 个问题来自同一篇论文，每种条件运行一次，不能用于推断总体优劣。",
        ],
    }
    if args.resume:
        existing_protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
        legacy_protocol = {
            **protocol,
            "notes": [
                *protocol["notes"][:-1],
                "两个问题来自同一篇论文，每种条件运行一次，不能用于推断总体优劣。",
            ],
        }
        if existing_protocol != protocol and existing_protocol != legacy_protocol:
            parser.error("已有协议与当前数据、模型或配置不一致，拒绝恢复")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_new(output / "protocol.json", protocol)
    for index, qid, question in selected_questions:
        for strategy in STRATEGIES:
            destination = output / f"q{index}-{strategy}.json"
            if args.resume and destination.exists():
                continue
            result = run_once(
                title, content, question, strategy, args.max_model_calls, args.max_output_tokens
            )
            result["question_id"] = qid
            write_new(destination, result)
            print(
                json.dumps(
                    {
                        "question_id": qid,
                        "strategy": strategy,
                        "status": result["status"],
                        "model_calls": result["actual_model_calls"],
                        "provider_reported_tokens": result["provider_reported_tokens"],
                        "decisions": result["followup_decisions"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
