"""从已有模型逐题输出提取可绑定的真实陈述，另存答案与引用的判分记录。"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from pydantic import ValidationError

from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import _bind_claims
from scripts.local_vlm_passages import make_input, polar_review_wording
from scripts.prepare_local_vlm_data import jsonl, write_split
from scripts.train_local_vlm import grade_answer


def build(args):
    with zipfile.ZipFile(args.archive) as source:
        raw = source.read(args.member)
    outputs = [json.loads(line) for line in raw.splitlines()]
    packets = {"bare": [], "explicit": []}
    labels = []
    for row, output in zip(jsonl(args.data), outputs, strict=True):
        question = row["payload"]["question"]
        if (row["id"], row["target"], question) != (output["id"], output["gold"], output["question"]):
            raise ValueError("已冻结输出与原题不符")
        try:
            answer = VisualAnswerOutput.model_validate_json(output["output"])
        except ValidationError:
            if output["scores"]["json_valid"]:
                raise
            continue
        claims, _, _, _ = _bind_claims(answer, row["payload"]["sources"], [])
        if not claims:
            continue
        if len(claims) != 1:
            raise ValueError("是非复核的固定输出应为单一陈述")
        word = claims[0]["text"].strip().rstrip(".。").strip().capitalize()
        if word not in {"Yes", "No"}:
            raise ValueError("真实模型输出不属于预设的是非结论")
        ids = claims[0]["source_ids"]
        sources = [s for s in row["payload"]["sources"] if s["source_id"] in ids]
        snapshot = hashlib.sha256((row["id"] + output["output"]).encode()).hexdigest()
        for form, entries in packets.items():
            wording = claims[0]["text"] if form == "bare" else polar_review_wording(question, word, form)
            payload = {
                "question": question,
                "sources": sources,
                "answer_claims": [{"claim_index": 0, "source_ids": ids, "text": wording}],
            }
            make_input(payload, {})
            entries.append(
                {
                    "id": row["id"],
                    "paper_id": row["paper_id"],
                    "snapshot_id": snapshot,
                    "origin": "frozen-v33-sft",
                    "task": "review",
                    "payload": payload,
                    "images": {},
                }
            )
        _, _, correct, cited = grade_answer(claims, row["target"]["claims"])
        if bool(correct and cited) != output["scores"].get("grounded", False):
            raise ValueError("已登记的答案和引用判分不同")
        labels.append(
            {
                "id": row["id"],
                "snapshot_id": snapshot,
                "paper_id": row["paper_id"],
                "word_correct": correct,
                "source_set_exact": cited,
                "word_and_source": correct and cited,
                "previous_verdict": output["post_verdicts"].get("0"),
                "claim": claims[0]["text"],
            }
        )
    args.out.mkdir(parents=True, exist_ok=False)
    for form, entries in packets.items():
        dest = args.out / form
        dest.mkdir()
        write_split(dest / "samples.jsonl", entries)
    with (args.out / "labels.jsonl").open("x", encoding="utf-8") as file:
        for label in labels:
            print(json.dumps(label, ensure_ascii=False), file=file)
    manifest = {
        "original_outputs": len(outputs),
        "fixed_claims": len(labels),
        "word_and_source": sum(r["word_and_source"] for r in labels),
        "output_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--member", required=True)
    build(parser.parse_args())
