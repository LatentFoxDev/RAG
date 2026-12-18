"""核对抽取答案和引文字节以及同题撤去证据后的表现。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.evaluate_local_vlm_passage_pairs import summarize
from scripts.prepare_local_vlm_data import INSUFFICIENT, jsonl, validate_answer
from scripts.train_local_vlm import dump, matches, token_f1
from scripts.train_local_vlm_extractive_reader import verified_rows


def rate(rows, predictions, threshold):
    source_count = 0
    available = 0
    f1 = 0.0
    converted = []
    for row, pred in zip(rows, predictions, strict=True):
        if (row["id"], row["paper_id"], row["payload"]["question"]) != (pred["id"], pred["paper_id"], pred["question"]):
            raise ValueError("预测题目或论文不一致")
        sources = row["payload"]["sources"]
        span = pred["binding"]
        claim, = pred["candidate"]["claims"]
        ref, = claim["references"]
        source, = [s for s in sources if s["source_id"] == ref["source_id"] and s["chunk_id"] == span["chunk_id"]]
        body = source["text"]
        if not (
            0 <= span["quote_start"] <= span["start"] < span["end"] <= span["quote_end"] <= len(body)
            and body[span["start"]:span["end"]] == claim["text"]
            and body[span["quote_start"]:span["quote_end"]] == ref["quote"]
            and hashlib.sha256(body.encode()).hexdigest() == span["text_sha256"]
            and validate_answer(pred["candidate"], sources, [])
        ):
            raise ValueError("答案区间或引用不绑定给定文本")
        accept = pred["answer_margin"] > threshold
        out = pred["candidate"] if accept else INSUFFICIENT
        if threshold == 0 and out != pred["output"]:
            raise ValueError("主运行的拒答决策有变动")
        visible = False
        if row["target"]["status"] == "answerable":
            gold, = row["target"]["claims"]
            original, = gold["references"]
            cited = ref["source_id"] == original["source_id"]
            source_count += cited
            available += 1
            f1 += token_f1(claim["text"], gold["text"]) if accept else 0
            visible = accept and cited and matches(claim["text"], gold["text"])
        else:
            visible = not accept
        converted.append({
            "id": row["id"], "paper_id": row["paper_id"], "question": pred["question"],
            "output": json.dumps(out, ensure_ascii=False), "gold": row["target"],
            "scores": {"visible_grounded": visible, "safe_refusal": not accept, "visible_claims": accept},
        })
    pair = summarize(rows, converted)
    return {**pair, "forced_source_matches": source_count, "answerable": available,
            "mean_answer_token_f1": f1 / available}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows, data_sha = verified_rows(args.data, "dev")
    trained = json.loads((args.run / "training-config.json").read_bytes())
    if data_sha != trained["dev_sha256"]:
        raise ValueError("评估输入指纹与训练登记不同")
    pred = args.run / "predictions.jsonl"
    entries = jsonl(pred)
    result = {name: rate(rows, entries, cutoff) for name, cutoff in (("primary", 0), ("odds4", math.log(4)))}
    result.update(data_sha256=data_sha, predictions_sha256=hashlib.sha256(pred.read_bytes()).hexdigest())
    dump(args.out, result)
    print(json.dumps({arm: {k: v for k, v in result[arm].items() if k != "by_paper_question"}
                      for arm in ("primary", "odds4")}, ensure_ascii=False))
