"""Score saved workbench chat runs with Ragas; never affects the workbench."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
import httpx
import ragas
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2@e8f8c211"


class LocalEmbeddings(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        raise NotImplementedError("Only asynchronous scoring is used")

    async def aembed_text(self, text, **kwargs):
        return (await self.aembed_texts([text]))[0]

    async def aembed_texts(self, texts, **kwargs):
        async with httpx.AsyncClient(timeout=45, trust_env=False) as client:
            response = await client.post(
                "http://127.0.0.1:8910/v1/embeddings",
                json={"input": texts, "model": EMBEDDING_MODEL, "encoding_format": "float"},
            )
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        if len(rows) != len(texts) or [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Invalid embedding batch")
        return [row["embedding"] for row in rows]


async def main(args):
    load_dotenv()
    output = args.output.resolve()
    sample = json.loads((output / "sample.json").read_text(encoding="utf-8"))
    target = output / args.results_dir
    target.mkdir(exist_ok=True)
    client = AsyncOpenAI(
        api_key=os.environ["RESEARCH_MODEL_API_KEY"],
        base_url=os.environ.get("RESEARCH_MODEL_BASE_URL", "https://api.deepseek.com/v1"),
        timeout=120,
        max_retries=1,
    )
    model_name = os.environ["RESEARCH_MODEL_NAME"]
    # Ragas defaults to 1024 tokens, which truncates structured extraction for
    # longer answers. Keep the corrected configuration consistent for all rows.
    llm = llm_factory(model_name, client=client, max_tokens=6000)
    context_recall = ContextRecall(llm=llm)
    context_precision = ContextPrecision(llm=llm)
    faithfulness = Faithfulness(llm=llm)
    correctness = FactualCorrectness(llm=llm, mode="f1")
    relevancy = AnswerRelevancy(llm=llm, embeddings=LocalEmbeddings(), strictness=3)
    semaphore = asyncio.Semaphore(3)

    async def safely(coro):
        async with semaphore:
            try:
                value = (await coro).value
                if not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError("Non-finite score")
                return {"value": float(value)}
            except Exception as exc:
                return {"error_type": type(exc).__name__}

    async def score(query, record):
        sources = record.get("capture", {}).get("sources", [])
        contexts = [
            row["text"] for row in sources if isinstance(row.get("text"), str) and row["text"].strip()
        ]
        status = record.get("body", {}).get("verification", {}).get("status")
        answer = record.get("body", {}).get("answer", "")
        if record.get("status_code") != 200 or not contexts:
            return {"status": "unscorable", "reason": "chat_failed_or_context_missing"}
        calls = {
            "context_recall": safely(
                context_recall.ascore(
                    user_input=query["query"],
                    reference=query["reference_answer"],
                    retrieved_contexts=contexts,
                )
            ),
        }
        if status == "supported" and answer:
            calls.update(
                {
                    "faithfulness": safely(
                        faithfulness.ascore(
                            user_input=query["query"], response=answer, retrieved_contexts=contexts
                        )
                    ),
                    "factual_correctness_f1": safely(
                        correctness.ascore(response=answer, reference=query["reference_answer"])
                    ),
                    "answer_relevancy": safely(relevancy.ascore(user_input=query["query"], response=answer)),
                }
            )
        values = await asyncio.gather(*calls.values())
        scores = dict(zip(calls, values, strict=True))
        context_verdicts = await asyncio.gather(
            *[
                safely(
                    context_precision.ascore(
                        user_input=query["query"],
                        reference=query["reference_answer"],
                        retrieved_contexts=[context],
                    )
                )
                for context in contexts
            ]
        )
        if all("value" in verdict for verdict in context_verdicts):
            verdicts = [int(v["value"] > 0.5) for v in context_verdicts]
            scores["context_precision"] = {
                "value": float(context_precision._calculate_average_precision(verdicts)),
                "per_context_verdict": verdicts,
            }
        else:
            scores["context_precision"] = {
                "error_type": "ContextVerdictFailure",
                "per_context": context_verdicts,
            }
        if status != "supported":
            for name in ("faithfulness", "factual_correctness_f1", "answer_relevancy"):
                scores[name] = {"skipped": "answer_not_shown_as_supported"}
        return {
            "status": "scored",
            "answer_review_status": status,
            "num_contexts": len(contexts),
            "scores": scores,
        }

    deadline = time.monotonic() + args.max_minutes * 60
    selected = sample["queries"][args.from_index : args.to_index]
    pending = {
        query["query_id"]: query
        for query in selected
        if not (target / (query["query_id"] + ".json")).exists()
    }
    while pending:
        available = [
            query for qid, query in pending.items() if (output / "chat-results" / (qid + ".json")).is_file()
        ]
        if not available:
            if not args.watch or time.monotonic() >= deadline:
                break
            await asyncio.sleep(3)
            continue
        query = available[0]
        source = output / "chat-results" / (query["query_id"] + ".json")
        try:
            record = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            await asyncio.sleep(1)
            continue
        started = time.perf_counter()
        result = await score(query, record)
        result.update(
            {
                "query_id": query["query_id"],
                "judge_model": model_name,
                "ragas_version": ragas.__version__,
                "seconds": time.perf_counter() - started,
                "judge_max_tokens": 6000,
                "embedding_model": EMBEDDING_MODEL,
            }
        )
        with (target / (query["query_id"] + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        print(
            f"ragas remaining={len(pending) - 1} {query['query_id']} {result['status']} {result['seconds']:.1f}s",
            flush=True,
        )
        del pending[query["query_id"]]
    await client.close()
    print(json.dumps({"remaining": len(pending)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--max-minutes", type=int, default=45)
    parser.add_argument("--results-dir", default="ragas-results-6000")
    parser.add_argument("--from-index", type=int, default=0)
    parser.add_argument("--to-index", type=int)
    asyncio.run(main(parser.parse_args()))
