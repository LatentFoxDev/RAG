"""对已冻结的人工表格问答按独立问句复算，保留官方原始分数。"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prepare_local_vlm_data import jsonl


def audit(rows, predictions, adjudications):
    if len(rows) != len(predictions):
        raise ValueError("原题与输出数量不一致")
    grouped = defaultdict(list)
    for row, output in zip(rows, predictions, strict=True):
        if (
            row["id"] != output["id"]
            or row["payload"]["question"] != output["question"]
            or row["target"] != output["gold"]
        ):
            raise ValueError("原题、顺序或参考答案与冻结预测不符")
        # 只有模型确实见到相同的内容才允许把多份参考答案合并。
        payload_digest = hashlib.sha256(
            json.dumps(row["payload"], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        group = (
            row["paper_id"],
            row["provenance"]["raw_question"],
            tuple(row["images"].values()),
            payload_digest,
            row["provenance"].get("candidate_pages", []) == [row["provenance"]["gold_page"]],
        )
        grouped[group].append((row, output))
    counts = Counter()
    details = []
    for (_, _, _, _, present), items in grouped.items():
        row, first = items[0]
        if (
            len(
                {json.dumps([r.get("post_answer"), r.get("citations")], ensure_ascii=False) for _, r in items}
            )
            != 1
        ):
            raise ValueError("相同输入的输出不同，应独立核查解码")
        supported = bool(first["scores"]["visible_claims"])
        if not present:
            counts["comparison_pages"] += 1
            counts["comparison_page_visible_answer"] += int(supported)
            continue
        key = row["provenance"]["question_id"]
        rule = adjudications.get(key)
        if rule and rule["decision"] == "published_reference_says_insufficient":
            refs = {
                text
                for r, _ in items
                for text in [
                    r["provenance"].get("source_answer"),
                    *(c["text"] for c in r["target"]["claims"]),
                ]
                if text
            }
            if rule["reference"] not in refs:
                raise ValueError("已核定的缺证原答案发生变化")
            if rule.get("pdf_sha256") and row["provenance"].get("pdf_sha256") != rule["pdf_sha256"]:
                raise ValueError("已核定的缺证原文指纹发生变化")
            counts["human_reference_insufficient"] += 1
            try:
                status = json.loads(first["model_output"])["status"]
            except (TypeError, KeyError, ValueError):
                status = None
            counts["insufficient_correctly_refused"] += int(not supported and status == "insufficient")
            continue
        counts["answerable_questions"] += 1
        correct = any(p["scores"]["visible_grounded"] for _, p in items)
        counts["strict_answer_and_source"] += int(correct)
        details.append(
            {
                "question": key,
                "reference_count": len(items),
                "strict": correct,
                "displayed": first.get("post_answer", ""),
            }
        )
    return {
        "annotation_rows": len(rows),
        "independent_inputs": len(grouped),
        "counts": counts,
        "questions": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "predictions", "adjudications", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = audit(jsonl(args.data), jsonl(args.predictions), json.loads(args.adjudications.read_bytes()))
    result["input_sha256"] = {
        k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
        for k in ("data", "predictions", "adjudications")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "questions"}))


if __name__ == "__main__":
    main()
