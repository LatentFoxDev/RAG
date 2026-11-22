"""Loopback-only deterministic model provider for isolated browser tests."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def respond(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.respond(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.respond(404, {"detail": "not found"})
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 1_000_000:
            return self.respond(400, {"detail": "invalid body"})
        body = json.loads(self.rfile.read(size))
        schema = json.loads(body["messages"][0]["content"].rsplit("\n", 1)[1])
        data = json.loads(body["messages"][1]["content"])["data"]
        if schema["title"] == "CoverageReview":
            value = {
                "verdicts": [{"aspect_id": "benchmark", "status": "supported", "reason": "原文支持"}],
                "requirements_complete": "yes",
                "missing_requirements": [],
            }
        else:
            sources = data["sources"]
            followup = next((s for s in sources if "GraniteBench" in s["text"]), None)
            aspect = {"aspect_id": "benchmark", "description": "核对评估基准", "status": "open", "evidence": []}
            if followup and len(data["previous_queries"]) > 1:
                aspect.update(
                    status="covered",
                    evidence=[{"source_id": followup["source_id"], "quote": "Lumen is evaluated on GraniteBench."}],
                )
                proposal = None
            else:
                first = next(s for s in sources if "RiverModel" in s["text"])
                proposal = {
                    "aspect_id": "benchmark",
                    "query": "Lumen evaluation benchmark",
                    "anchor_source_id": first["source_id"],
                    "anchor_quote": "Lumen",
                }
            value = {"aspects": [aspect], "next_query": proposal, "reason": "隔离测试"}
        return self.respond(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
                "usage": {"total_tokens": 30},
            },
        )


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8891), Handler).serve_forever()
