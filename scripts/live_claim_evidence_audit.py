"""Opt-in public QASPER citation-audit smoke check; invokes a paid model API."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.evidence import bind_evidence


def main():
    parser = argparse.ArgumentParser(description="公开资料逐引用核验真实接口检查，会产生费用")
    parser.add_argument("--output", required=True, help="新的 JSON 文件")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("输出文件已存在")
    corpus = Path("artifacts/qasper-bm25-gomro324/dataset/corpus.jsonl")
    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    desired = {"qasper:1604.02038:s6:p6", "qasper:1604.02038:s6:p7"}
    selected = [row for row in rows if row["id"] in desired]
    if len(selected) != 2:
        parser.error("公开文献样本缺失")
    with TemporaryDirectory(prefix="claim-audit-live-") as directory:
        settings = Settings(data_dir=Path(directory), model_deepseek_thinking="disabled")
        app = create_app(settings)
        with TestClient(app) as client:
            response = client.post(
                "/api/projects", json={"title": "公开证据核验", "question": "论文使用哪些基线？"}
            )
            response.raise_for_status()
            pid = response.json()["id"]
            evidence = []
            for row in selected:
                response = client.post(
                    f"/api/projects/{pid}/documents", json={"title": row["title"], "content": row["text"]}
                )
                response.raise_for_status()
                doc = response.json()
                chunks = [
                    chunk for chunk in app.state.store.list(pid, "chunk") if chunk["document_id"] == doc["id"]
                ]
                citations, errors = bind_evidence(
                    [{"chunk_id": chunks[0]["id"], "quote": chunks[0]["text"][:300]}], chunks
                )
                if errors or len(citations) != 1:
                    raise RuntimeError("无法绑定公开证据")
                evidence.extend(citations)
            claim = app.state.store.put(
                pid,
                "claim",
                {
                    "text": "该论文比较了 LDA、Doc-NADE、HTMM 和 GMNTM 四种基线。",
                    "evidence": evidence,
                    "status": "unreviewed",
                    "reason": "待复核",
                    "reviewed_by": "none",
                },
            )
            result = client.post(f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits")
            summary = {"kind": "live_public_smoke_not_accuracy_evaluation", "http_status": result.status_code}
            if result.status_code == 201:
                audit = result.json()
                summary.update(
                    reviewed_by=audit["reviewed_by"],
                    current=audit["current"],
                    assessments=audit["assessments"],
                    claim_unchanged=app.state.store.get(pid, "claim", claim["id"])["reviewed_by"] == "none",
                    history_count=len(
                        client.get(f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits").json()
                    ),
                )
            else:
                summary["error"] = result.json().get("detail", "请求未完成")
    with output.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "assessments"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
