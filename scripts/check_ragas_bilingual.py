"""Diagnose a cross-language Ragas judge on simple known statements."""

import asyncio
import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import FactualCorrectness, Faithfulness


async def main():
    load_dotenv()
    client = AsyncOpenAI(
        api_key=os.environ["RESEARCH_MODEL_API_KEY"],
        base_url=os.environ.get("RESEARCH_MODEL_BASE_URL", "https://api.deepseek.com/v1"),
        timeout=120,
        max_retries=1,
    )
    llm = llm_factory(os.environ["RESEARCH_MODEL_NAME"], client=client, max_tokens=6000)
    accuracy, faith = FactualCorrectness(llm=llm), Faithfulness(llm=llm)
    reference = "The blockchain can collect and process up to five transactions at a time."
    for name, answer in [
        ("english_same", reference),
        ("chinese_same", "区块链一次最多可以处理五笔交易。"),
        ("chinese_wrong", "区块链一次最多可以处理三笔交易。"),
    ]:
        for metric_name, coro in [
            ("factual_correctness_f1", accuracy.ascore(response=answer, reference=reference)),
            (
                "faithfulness",
                faith.ascore(
                    user_input="How many transactions?", response=answer, retrieved_contexts=[reference]
                ),
            ),
        ]:
            try:
                result = await coro
                print(json.dumps({"case": name, "metric": metric_name, "value": result.value}), flush=True)
            except Exception as exc:
                print(
                    json.dumps({"case": name, "metric": metric_name, "error_type": type(exc).__name__}),
                    flush=True,
                )
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
