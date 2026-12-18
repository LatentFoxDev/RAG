"""对真实检索快照执行本地生成和复核，推理输入无需填入研究者答案。"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse

from research_agent.config import Settings
from research_agent.llm import ModelClient
from research_agent.visual_answer import _bind_claims
from scripts.local_vlm_passages import PASSAGE_ID, make_input
from scripts.local_vlm_study_client import StudyClient
from scripts.prepare_local_vlm_data import jsonl
from scripts.train_local_vlm import generate, review_rows_by_index, run_review


def predict(model, row, directory, args):
    if "target" in row or "evidence_packet" in row or "gold" in row:
        raise ValueError("真实快照的生成输入不能混入参考答案")
    make_input(row["payload"], row["images"])
    native = []
    start = time.monotonic()
    value, raw, images, _, _ = generate(model, None, row, directory, args, None, on_wire=native.append)
    if row["task"] == "review":
        verdicts = review_rows_by_index(value, len(row["payload"]["answer_claims"]))
        return {
            "id": row["id"],
            "paper_id": row["paper_id"],
            "question": row["payload"]["question"],
            "snapshot_id": row["snapshot_id"],
            "model_output": native[-1] if native else raw,
            "parsed_status": "reviewed" if verdicts else "invalid",
            "post_verdicts": verdicts,
            "seconds": round(time.monotonic() - start, 3),
        }
    claims, verdicts, rejected = [], {}, 0
    status = "invalid"
    if value is not None:
        status = value.status
        claims, _, _, rejected = _bind_claims(value, row["payload"]["sources"], images)
        if claims:
            claims, verdicts = run_review(model, None, row, claims, directory, args, None, value)
    return {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "question": row["payload"]["question"],
        "snapshot_id": row["snapshot_id"],
        "model_output": native[-1] if native else raw,
        "parsed_status": status,
        "rejected_claims": rejected,
        "post_claims": claims,
        "post_verdicts": verdicts,
        "seconds": round(time.monotonic() - start, 3),
    }


def main(args):
    endpoint = urlparse(args.server_url)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or endpoint.username
        or endpoint.password
    ):
        raise ValueError("实验服务必须运行在本机回环地址")
    args.cited_review = False
    args.out.mkdir(parents=True, exist_ok=True)
    rows = jsonl(args.data)
    ident = {
        "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "model": args.checkpoint,
        "prompt_profile": args.prompt_profile,
        "server_identity": args.server_identity,
        "rows": len(rows),
    }
    config = args.out / "run-config.json"
    if config.exists() and json.loads(config.read_bytes()) != ident:
        raise ValueError("不同权重或输入不能续写同一预测集")
    if not config.exists():
        with config.open("x", encoding="utf-8") as f:
            json.dump(ident, f, indent=2)
    settings = Settings(
        _env_file=None,
        local_answer_base_url=args.server_url,
        local_answer_model_name=args.server_model,
        local_answer_profile="concise",
        local_answer_image_position="first",
        model_name=args.server_model,
        model_base_url=args.server_url,
        model_api_key="",
        model_allow_no_key=True,
        model_timeout=180,
        model_max_tokens=1024,
    )
    model = (
        StudyClient(settings, PASSAGE_ID)
        if args.prompt_profile == PASSAGE_ID
        else ModelClient(settings, local_answer=True)
    )
    dest = args.out / "predictions.jsonl"
    done = jsonl(dest) if dest.exists() else []
    if len(done) > len(rows) or any(
        (r["id"], r["snapshot_id"]) != (p["id"], p["snapshot_id"]) for r, p in zip(rows, done)
    ):
        raise ValueError("已完成的预测与快照顺序不同")
    with dest.open("a", encoding="utf-8", newline="\n") as out:
        for row in rows[len(done) :]:
            result = predict(model, row, args.data.parent, args)
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), file=out, flush=True)
            done.append(result)
    stats = {
        **ident,
        "displayed": sum(bool(i.get("post_claims")) for i in done),
        "invalid": sum(i["parsed_status"] == "invalid" for i in done),
    }
    tmp = args.out / "metrics.pending.json"
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    tmp.replace(args.out / "metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("server-url", "server-model", "server-identity", "checkpoint"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--prompt-profile", choices=("concise", PASSAGE_ID), required=True)
    parser.add_argument("--polar-review-form", choices=("bare", "explicit"), default="bare")
    main(parser.parse_args())
