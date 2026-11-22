"""Public-paper DeepSeek diagnostic; stores usage counts only, never reasoning text."""

import argparse
import json
from pathlib import Path

import httpx

from research_agent.config import Settings
from scripts import agent_strategy_pilot as pilot
from scripts.live_model_smoke import CountedModel


async def run(mode, title, content, question):
    records = []

    class TraceTransport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            if mode == "disabled":
                payload = json.loads(await request.aread())
                payload["thinking"] = {"type": "disabled"}
                headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
                request = httpx.Request(request.method, request.url, headers=headers, json=payload)
            response = await super().handle_async_request(request)
            body = await response.aread()
            await response.aclose()
            try:
                data = json.loads(body)
                usage = data.get("usage") or {}
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                details = usage.get("completion_tokens_details") or {}
                records.append(
                    {
                        "http_status": response.status_code,
                        "finish_reason": choice.get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                        "reasoning_tokens": details.get("reasoning_tokens"),
                        "reasoning_characters": len(message.get("reasoning_content") or ""),
                        "visible_characters": len(message.get("content") or ""),
                    }
                )
            except (ValueError, TypeError, IndexError, AttributeError):
                records.append({"http_status": response.status_code, "unparseable": True})
            headers = {
                k: v
                for k, v in response.headers.items()
                if k.lower() not in {"content-encoding", "content-length", "transfer-encoding"}
            }
            return httpx.Response(response.status_code, headers=headers, content=body, request=request)

    class TraceModel(CountedModel):
        def __init__(self, settings):
            super().__init__(settings)
            self.transport = TraceTransport()

    pilot.CountedModel = TraceModel
    import asyncio

    result = await asyncio.to_thread(pilot.run_once, title, content, question, "never", 6, 6000)
    return result, records


def main():
    parser = argparse.ArgumentParser(description="真实 DeepSeek 推理开关观察，会产生费用")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    settings = Settings()
    if not settings.model_base_url.rstrip("/").startswith("https://api.deepseek.com/"):
        parser.error("此探针仅发送到 DeepSeek 官方接口")
    rows = [json.loads(line) for line in pilot.SOURCE.read_text(encoding="utf-8").splitlines()]
    selected = [row for row in rows if row["document_id"] == pilot.PAPER]
    title = selected[0]["title"]
    content = "\n\n".join(row["text"] for row in selected)
    question = pilot.QUESTIONS[0][1]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    pilot.write_new(
        output / "protocol.json",
        {
            "model": settings.model_name,
            "question": question,
            "modes": ["default", "disabled"],
            "max_tokens": 6000,
            "max_model_calls": 6,
            "note": "同问题各一次，顺序固定，不验证事实，不得推断普遍优劣。",
        },
    )
    import asyncio

    for mode in ("default", "disabled"):
        result, records = asyncio.run(run(mode, title, content, question))
        pilot.write_new(output / f"{mode}.json", {"result": result, "response_counts": records})
        print(
            json.dumps(
                {
                    "mode": mode,
                    "status": result["status"],
                    "calls": result["actual_model_calls"],
                    "response_counts": records,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
