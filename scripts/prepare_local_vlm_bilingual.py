"""用中文平行题在相同原文、原页和标注下比较本地生成模型。"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from scripts.prepare_local_vlm_data import jsonl, validate_answer
from scripts.prepare_local_vlm_passage_packets import check_image


def chart_id(row):
    return hashlib.sha256(row["id"].encode()).hexdigest()[:10]


def build(args):
    translations = json.loads(args.translations.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "assets").mkdir()
    result = {"en": [], "zh": []}
    for kind, path in (("text", args.text), ("chart", args.chart)):
        rows = [r for r in jsonl(path) if r["task"] == "answer"]
        keys = translations[f"{args.split}_{kind}"]
        selected = {}
        for row in rows:
            if row["target"]["status"] != "answerable":
                continue
            short = row["provenance"]["question_id"][:10] if kind == "text" else chart_id(row)
            if short in keys:
                token = row["paper_id"], row["payload"]["question"]
                if token in selected:
                    raise ValueError("同一正例出现多次")
                selected[token] = short
        if set(selected.values()) != set(keys) or len(selected) != len(keys):
            raise ValueError(f"{kind} 翻译缺少可核验的原始样本")
        for row in rows:
            token = row["paper_id"], row["payload"]["question"]
            if token not in selected:
                continue
            short = selected[token]
            translated_q, translated_a = keys[short]
            sources = row["payload"]["sources"]
            by_id = {s["source_id"]: s for s in sources}
            paths = {}
            for sid, rel in row["images"].items():
                root = path.parent.resolve()
                original = (root / rel).resolve(strict=True)
                if not original.is_relative_to(root):
                    raise ValueError("页图超出源目录")
                paths[sid] = check_image(original, by_id[sid], args.out)
            for lang in result:
                version = copy.deepcopy(row)
                version["id"] = f"{row['id']}:bilingual-{lang}"
                version["images"] = paths
                version["origin"] = f"bilingual-{kind}-{lang}"
                version["provenance"] = {
                    **version.get("provenance", {}),
                    "parallel_source_id": row["id"],
                    "language": lang,
                    "translation": "助手翻译并按英文原标注核对" if lang == "zh" else "原发布标注",
                    "original_question": row["payload"]["question"],
                    "original_target": row["target"],
                }
                if lang == "zh":
                    version["payload"]["question"] = translated_q
                    if version["target"]["status"] == "answerable":
                        (claim,) = version["target"]["claims"]
                        claim["text"] = translated_a
                if not validate_answer(version["target"], sources, list(paths.items())):
                    raise ValueError("平行问答无法绑定原始引文")
                result[lang].append(version)
    stats = {}
    for lang, rows in result.items():
        path = args.out / (lang + ".jsonl")
        with path.open("x", encoding="utf-8", newline="\n") as dest:
            for row in rows:
                dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stats[lang] = {
            "rows": len(rows),
            "papers": len({r["paper_id"] for r in rows}),
            "positive": sum(r["target"]["status"] == "answerable" for r in rows),
            "image_rows": sum(bool(r["images"]) for r in rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    stats["translation_sha256"] = hashlib.sha256(args.translations.read_bytes()).hexdigest()
    (args.out / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("text", "chart", "translations", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
