"""Audit identical contexts, request hashes, output variation and judge variation."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import fingerprint, publish_new, read_json


def compare(row, a, b, ja, jb):
    left, right = row["arms"]["independent"], row["arms"]["fusion"]
    return dict(
        same_candidate_order=left["candidate_ids"] == right["candidate_ids"],
        same_candidate_set=set(left["candidate_ids"]) == set(right["candidate_ids"]),
        same_selected_order=left["selected"] == right["selected"],
        same_request_hash=a["input_sha256"] == b["input_sha256"],
        same_answer_text=a["parsed"]["answer"] == b["parsed"]["answer"],
        same_parsed_answer=a["parsed"] == b["parsed"],
        same_provider_fingerprint=a.get("system_fingerprint") == b.get("system_fingerprint"),
        judge_correctness_disagrees=ja["parsed"]["answer_correctness"] != jb["parsed"]["answer_correctness"],
        judge_support_disagrees=ja["parsed"]["citation_support"] != jb["parsed"]["citation_support"],
    )


def audit(sample, study, retrieval, retrieval_audit, answers, judges, output):
    sample_data, study_data = read_json(sample / "sample.json"), read_json(study / "protocol.json")
    checks = read_json(retrieval_audit / "verification.json")
    rsum = read_json(retrieval / "summary.json")
    if (
        checks["status"] != "passed"
        or checks["study_sha256"] != digest((study / "protocol.json").read_bytes())
        or checks["retrieval_sha256"] != digest((retrieval / "summary.json").read_bytes())
        or study_data["sample_sha256"] != digest((sample / "sample.json").read_bytes())
        or rsum["prepared_sha256"] != digest((retrieval / "prepared.json").read_bytes())
    ):
        raise ValueError("样本或检索结果身份不匹配")
    for name, sha in study_data["code_sha256"].items():
        if digest((Path(__file__).parent / name).read_bytes()) != sha:
            raise ValueError("固定实验代码发生变化")
    summaries = {}
    for phase, directory in (("answer", answers), ("judge", judges)):
        conf, result = read_json(directory / "protocol.json"), read_json(directory / "summary.json")
        if (
            result["phase"] != phase
            or result["status"] != "complete"
            or result["protocol_sha256"] != fingerprint(conf)
            or conf["sample_sha256"] != digest((sample / "sample.json").read_bytes())
            or conf["retrieval_sha256"] != digest((retrieval / "summary.json").read_bytes())
        ):
            raise ValueError("模型响应协议不一致")
        if phase == "judge" and conf["answer_summary_sha256"] != digest(
            (answers / "summary.json").read_bytes()
        ):
            raise ValueError("评审与回答不绑定")
        summaries[phase] = result
    records = read_json(retrieval / "prepared.json")
    if len(records) != sample_data["count"]:
        raise ValueError("问题数量不一致")
    totals, cases = Counter(), []
    for row in records:
        qid = row["query_id"]
        values = {}
        for phase, directory in (("answer", answers), ("judge", judges)):
            for arm in ("independent", "fusion"):
                name = digest(f"{qid}:{arm}".encode()) + ".json"
                path = directory / "results" / name
                if summaries[phase]["result_file_sha256"].get(name) != digest(path.read_bytes()):
                    raise ValueError("模型响应文件与指纹不一致")
                item = read_json(path)
                if item["query_id"] != qid or item["arm"] != arm or item["status"] != "ok":
                    raise ValueError("模型响应身份或状态不一致")
                values[(phase, arm)] = item
        comparison = compare(
            row,
            values[("answer", "independent")],
            values[("answer", "fusion")],
            values[("judge", "independent")],
            values[("judge", "fusion")],
        )
        totals.update(k for k, v in comparison.items() if v)
        cases.append(dict(query_id=qid, paper_id=row["paper_id"], **comparison))
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        questions=len(records),
        counts=dict(totals),
        per_question=cases,
        study_sha256=digest((study / "protocol.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "相同输入上的输出差异反映生成和评审波动，不能归因于检索方法。",
            "模型自评不等于独立人工判定。",
        ],
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="检验两组上下文和提示是否相同")
    for name in ("sample", "study", "retrieval", "retrieval-audit", "answers", "judges", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.sample, args.study, args.retrieval, args.retrieval_audit, args.answers, args.judges, args.output
    )
    print({"status": result["status"], "questions": result["questions"], "counts": result["counts"]})


if __name__ == "__main__":
    main()
