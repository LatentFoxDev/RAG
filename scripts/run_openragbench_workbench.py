"""Run the actual workbench endpoints on a frozen Open RAGBench sample.

The experimental SQLite database is isolated from the user's workspace. Chat
questions have separate conversations over identical cloned source records.
Reference answers/labels are never sent to the workbench or its model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import ROOT, Settings
from research_agent.llm import ModelClient


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


class CapturingModel(ModelClient):
    def __init__(self, settings):
        super().__init__(settings)
        self.records = {}

    async def structured(self, task, payload, schema, before_call=None, on_usage=None, **kwargs):
        name = schema.__name__
        question = payload.get("question")
        if name not in {"AnswerOutput", "AnswerReviewOutput"} or not question:
            return await super().structured(task, payload, schema, before_call, on_usage, **kwargs)
        record = self.records.setdefault(question, {"calls": []})
        call = {"schema": name, "attempts": 0, "tokens": 0}
        record["calls"].append(call)
        if name == "AnswerOutput":
            record["sources"] = payload["sources"]
            record["history_length"] = len(payload["history"])
            record["memory_length"] = len(payload["memory"])

        def attempt():
            call["attempts"] += 1
            if before_call:
                before_call()

        def usage(tokens):
            call["tokens"] += tokens
            if on_usage:
                on_usage(tokens)

        try:
            result = await super().structured(task, payload, schema, attempt, usage, **kwargs)
            call["result"] = result.model_dump()
            return result
        except Exception as exc:
            call["error_type"] = type(exc).__name__
            raise


def settings_for(output):
    return Settings(
        data_dir=output / "isolated-workbench",
        embedding_base_url="http://127.0.0.1:8910/v1",
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2@e8f8c211",
        embedding_api_key=SecretStr("local-unused"),
        visual_model_dir=str(ROOT / "models/siglip2-base-patch16-512-a89f5c50"),
        colsmol_adapter_dir=str(ROOT / "models/colsmol-500m-local-0aaa9726"),
        colsmol_base_dir=str(ROOT / "models/colsmol-base-650243e9"),
        visual_device="auto",
    )


def require_ok(response):
    if not response.is_success:
        raise RuntimeError(f"Workbench HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def setup(client, output, sample):
    setup_path = output / "workbench-setup.json"
    if setup_path.exists():
        raise FileExistsError("Setup already exists; use the recorded project and do not overwrite it")
    project = require_ok(
        client.post("/api/projects", json={"title": "Open RAGBench 隔离评测", "question": "科研文献检索"})
    )
    docs = {}
    start = time.perf_counter()
    for i, row in enumerate(sample["documents"], 1):
        path = output / row["relative_path"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("PDF hash does not match the frozen sample")
        result = require_ok(
            client.post(
                f"/api/projects/{project['id']}/documents/upload",
                files={"file": (path.name, raw, "application/pdf")},
            )
        )
        docs[row["document_id"]] = result["id"]
        print(f"upload {i}/{len(sample['documents'])} {row['document_id']}", flush=True)
    write_new(
        setup_path,
        {
            "project_id": project["id"],
            "document_ids": docs,
            "sample_sha256": hashlib.sha256((output / "sample.json").read_bytes()).hexdigest(),
            "upload_seconds": time.perf_counter() - start,
        },
    )


def load_setup(output):
    setup = json.loads((output / "workbench-setup.json").read_text(encoding="utf-8"))
    if setup["sample_sha256"] != hashlib.sha256((output / "sample.json").read_bytes()).hexdigest():
        raise ValueError("Frozen sample changed after setup")
    return setup


def index(client, output, sample, prepared):
    pid = prepared["project_id"]
    directory = output / "index-records"
    for i, row in enumerate(sample["documents"], 1):
        dest = directory / (row["document_id"] + ".json")
        if dest.exists():
            continue
        start = time.perf_counter()
        response = client.post(
            f"/api/projects/{pid}/multimodal/colsmol/index/{prepared['document_ids'][row['document_id']]}"
        )
        record = {
            "status_code": response.status_code,
            "seconds": time.perf_counter() - start,
            "body": response.json(),
        }
        write_new(dest, record)
        print(
            f"index {i}/{len(sample['documents'])} {row['document_id']} HTTP {response.status_code} {record['seconds']:.1f}s",
            flush=True,
        )
        if not response.is_success:
            raise RuntimeError("Visual indexing failed; preserving all outputs for diagnosis")


def unified(client, output, sample, prepared, workers=1):
    pid = prepared["project_id"]

    def one(item):
        i, query = item
        dest = output / "unified-results" / (query["query_id"] + ".json")
        if dest.exists():
            return
        start = time.perf_counter()
        try:
            response = client.post(
                f"/api/projects/{pid}/retrieve/unified", json={"query": query["query"], "limit": 20}
            )
            result = {
                "status_code": response.status_code,
                "seconds": time.perf_counter() - start,
                "body": response.json(),
            }
        except Exception as exc:
            result = {
                "status_code": None,
                "seconds": time.perf_counter() - start,
                "error_type": type(exc).__name__,
            }
        write_new(dest, result)
        trace = result.get("body", {}).get("trace", {})
        print(
            f"unified {i}/{len(sample['queries'])} {query['query_id']} HTTP {result['status_code']} {result['seconds']:.1f}s BGE={trace.get('text_rerank', {}).get('status')} Qwen={trace.get('multimodal_rerank', {}).get('status')}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(one, enumerate(sample["queries"], 1)))


def clone_for_chat(store, base_pid, qid):
    project = store.create_project("隔离问答 " + qid, "科研文献检索")
    pid = project["id"]
    docs, chunks = store.list(base_pid, "document"), store.list(base_pid, "chunk")
    # Use a project-unique prefix: an interrupted attempt may have already
    # inserted records for this question into a different isolated project.
    doc_ids = {doc["id"]: pid + "-" + doc["id"] for doc in docs}
    records = []
    for doc in docs:
        value = {k: v for k, v in doc.items() if k not in {"id", "project_id"}}
        records.append(("document", value, doc_ids[doc["id"]]))
    for chunk in chunks:
        value = {k: v for k, v in chunk.items() if k not in {"id", "project_id"}}
        value["document_id"] = doc_ids[chunk["document_id"]]
        records.append(("chunk", value, pid + "-" + chunk["id"]))
    store.put_many(pid, records)
    return pid, doc_ids


def chat(client, app, model, output, sample, prepared):
    questions = [item["query"] for item in sample["queries"]]
    if len(questions) != len(set(questions)):
        raise ValueError("Capture needs unique question texts")
    for i, query in enumerate(sample["queries"], 1):
        qid = query["query_id"]
        dest = output / "chat-results" / (qid + ".json")
        if dest.exists():
            continue
        claims = output / "chat-claims"
        claims.mkdir(exist_ok=True)
        claim = claims / (qid + ".lock")
        try:
            with claim.open("x", encoding="utf-8") as stream:
                stream.write(
                    "active; remove this experiment-owned lock only after confirming its worker has stopped"
                )
        except FileExistsError:
            print(f"chat {qid} already claimed; skipped", flush=True)
            continue
        try:
            if dest.exists():
                continue
            pid, doc_ids = clone_for_chat(app.state.store, prepared["project_id"], qid)
            start = time.perf_counter()
            try:
                response = client.post(f"/api/projects/{pid}/chat", json={"message": query["query"]})
                result = {
                    "status_code": response.status_code,
                    "seconds": time.perf_counter() - start,
                    "body": response.json(),
                }
            except Exception as exc:
                result = {
                    "status_code": None,
                    "seconds": time.perf_counter() - start,
                    "error_type": type(exc).__name__,
                }
            result.update(
                {
                    "cloned_project_id": pid,
                    "document_ids": doc_ids,
                    "capture": model.records.pop(query["query"], {}),
                }
            )
            write_new(dest, result)
            status = result.get("body", {}).get("verification", {}).get("status")
            print(
                f"chat {i}/{len(sample['queries'])} {qid} HTTP {result['status_code']} {result['seconds']:.1f}s review={status}",
                flush=True,
            )
        finally:
            claim.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["setup", "index", "unified", "chat"], required=True)
    parser.add_argument(
        "--from-index", type=int, default=0, help="zero-based first query (for separately run chat shards)"
    )
    parser.add_argument("--to-index", type=int, help="exclusive last query (for separately run chat shards)")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    sample = json.loads((output / "sample.json").read_text(encoding="utf-8"))
    settings = settings_for(output)
    if not (settings.model_configured and settings.cross_encoder_url and settings.multimodal_reranker_url):
        raise RuntimeError("Actual model and both rerankers must be configured")
    model = CapturingModel(settings)
    app = create_app(settings, model)
    with TestClient(app) as client:
        if args.phase == "setup":
            setup(client, output, sample)
        else:
            prepared = load_setup(output)
            if args.phase == "index":
                index(client, output, sample, prepared)
            elif args.phase == "unified":
                unified(client, output, sample, prepared, args.workers)
            else:
                if args.from_index < 0 or (args.to_index is not None and args.to_index < args.from_index):
                    raise ValueError("Invalid query interval")
                subset = {**sample, "queries": sample["queries"][args.from_index : args.to_index]}
                chat(client, app, model, output, subset, prepared)


if __name__ == "__main__":
    main()
