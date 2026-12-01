"""Check that Ragas can score simple positive and negative synthetic claims."""

import asyncio
import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness


async def main():
    load_dotenv()
    client = AsyncOpenAI(
        api_key=os.environ["RESEARCH_MODEL_API_KEY"],
        base_url=os.environ.get("RESEARCH_MODEL_BASE_URL", "https://api.deepseek.com/v1"),
        timeout=120,
        max_retries=1,
    )
    llm = llm_factory(os.environ["RESEARCH_MODEL_NAME"], client=client, max_tokens=6000)
    faith = Faithfulness(llm=llm)
    recall = ContextRecall(llm=llm)
    precision = ContextPrecision(llm=llm)
    cases = [
        ("supported", "The moon is made of cheese.", ["The moon is made of cheese."]),
        ("unsupported", "The moon is made of cheese.", ["The moon is made of rock."]),
    ]
    for name, answer, contexts in cases:
        try:
            result = await faith.ascore(
                user_input="What is the moon made of?", response=answer, retrieved_contexts=contexts
            )
            print(json.dumps({"metric": "faithfulness", "case": name, "value": result.value}), flush=True)
        except Exception as exc:
            print(
                json.dumps({"metric": "faithfulness", "case": name, "error_type": type(exc).__name__}),
                flush=True,
            )
    for name, reference, contexts in cases:
        try:
            result = await recall.ascore(
                user_input="What is the moon made of?", reference=reference, retrieved_contexts=contexts
            )
            print(json.dumps({"metric": "context_recall", "case": name, "value": result.value}), flush=True)
        except Exception as exc:
            print(
                json.dumps({"metric": "context_recall", "case": name, "error_type": type(exc).__name__}),
                flush=True,
            )
        try:
            result = await precision.ascore(
                user_input="What is the moon made of?", reference=reference, retrieved_contexts=contexts
            )
            print(
                json.dumps({"metric": "context_precision", "case": name, "value": result.value}), flush=True
            )
        except Exception as exc:
            print(
                json.dumps({"metric": "context_precision", "case": name, "error_type": type(exc).__name__}),
                flush=True,
            )
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
