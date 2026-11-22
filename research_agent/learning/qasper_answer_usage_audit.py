"""Audit successful provider usage across the fixed pilot, test and case phases."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import fingerprint, publish_new, read_json


def audit(directories, output):
    totals, by_phase, models, fingerprints = Counter(), [], Counter(), Counter()
    for directory in directories:
        conf, summary = read_json(directory / "protocol.json"), read_json(directory / "summary.json")
        if summary["status"] != "complete" or summary["protocol_sha256"] != fingerprint(conf):
            raise ValueError("模型调用结果或协议不完整")
        files = summary["result_file_sha256"]
        if len(files) != summary["calls"]:
            raise ValueError("模型调用文件数量不一致")
        phase = Counter()
        for name, sha in files.items():
            path = directory / "results" / name
            if Path(name).name != name or digest(path.read_bytes()) != sha:
                raise ValueError("模型调用结果哈希不一致")
            result = read_json(path)
            if result["status"] != "ok":
                raise ValueError("存在失败请求，无法按完整成功使用量汇总")
            usage = result.get("usage")
            if not isinstance(usage, dict):
                phase["missing_usage"] += 1
            else:
                fields = (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "prompt_cache_hit_tokens",
                    "prompt_cache_miss_tokens",
                )
                for key in fields:
                    value = usage.get(key)
                    if type(value) is not int or value < 0:
                        raise ValueError("缺少有效的 token 使用字段")
                    phase[key] += value
                if (
                    usage["prompt_tokens"]
                    != usage["prompt_cache_hit_tokens"] + usage["prompt_cache_miss_tokens"]
                ):
                    raise ValueError("缓存输入 token 与总输入不一致")
                if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                    raise ValueError("输入输出 token 与总数不一致")
            phase["calls"] += 1
            models[str(result.get("provider_model"))] += 1
            fingerprints[str(result.get("system_fingerprint"))] += 1
        for key, value in phase.items():
            totals[key] += value
        for key, value in summary["usage_reported"].items():
            if phase[key] != value:
                raise ValueError("阶段 token 汇总与逐次使用量不一致")
        by_phase.append(
            dict(
                directory=str(directory),
                phase=summary["phase"],
                **phase,
                summary_sha256=digest((directory / "summary.json").read_bytes()),
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        totals=dict(totals),
        by_phase=by_phase,
        provider_models=dict(models),
        system_fingerprints=dict(fingerprints),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitation="token 取自成功响应；实际扣费、优惠和汇率以服务商账单为准。",
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="真实模型请求使用量核验")
    parser.add_argument("--directory", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.directory, args.output)
    print(
        {"status": result["status"], "totals": result["totals"], "provider_models": result["provider_models"]}
    )


if __name__ == "__main__":
    main()
