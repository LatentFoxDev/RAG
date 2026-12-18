"""基于冻结的 C、F 答卷复算逐题对比，模拟图表另算成对答对率。"""

import json
import os
import re
import sys
from pathlib import Path

import f_compare as fc
from g_data import ROOT, sha

F = Path("training_f3")
REVIEW = Path("review_f")
C = Path("training_c/C/epoch-1")
FINAL = F / "F/epoch-1"
G = ROOT / "G/epoch-1"


def config(folder):
    return json.loads((folder / "run-config.json").read_bytes())


def append(data, arm, adapter, folder, variants):
    for variant in variants:
        path = Path(os.environ["HOLD"]) if variant == "orig" else fc.POS / "data" / (variant + ".jsonl")
        samples = fc.read(path, fc.DATA[variant])
        if variant == "orig":
            originals = {q["id"]: q for q in samples}
        expected = config(F / f"eval-{variant}")
        dest = folder / (variant if arm == "F250" else f"eval-{variant}")
        if config(dest) != dict(expected, adapter=str(adapter.resolve())):
            raise ValueError(dest)
        for q, p in zip(samples, fc.read(dest / "predictions.jsonl"), strict=True):
            mode, key = q["id"].split("~") if variant == "multi" else (variant, q["id"])
            rec = data["fixed" if mode == "fixed-m" else mode][key]
            rec[arm] = fc.score(q, p, originals[key])


def synthetic():
    src = ROOT / "hold.jsonl"
    samples = fc.read(src)
    stats = {}
    for arm, adapter in zip("CFG", (C, FINAL, G), strict=True):
        folder = ROOT / f"diag-{arm}"
        expected = dict(
            config(F / "eval-orig"),
            adapter=str(adapter.resolve()),
            rows=96,
            data_sha256=sha(src.read_bytes()),
        )
        if config(folder) != expected or len(samples) != 96:
            raise ValueError(arm)
        flags = []
        for q, p in zip(samples, fc.read(folder / "predictions.jsonl"), strict=True):
            if q["id"] != p["id"] or q["target"] != p["gold"]:
                raise ValueError(q["id"])
            answer = p.get("answer") or ""
            gold = q["target"]["claims"][0]["text"]
            if gold.startswith("Model "):
                ok = re.findall(r"\b[JKMNPQRS]\b", answer.upper()) == [gold[-1]]
            else:
                nums = re.findall(r"(?<![\w.])\d+(?:\.\d+)?", answer)
                ok = len(nums) == 1 and float(nums[0]) == float(gold[:-1])
            flags.append(bool(ok and p.get("citations") == ["P1"] and not p.get("rejected_claims")))
        stats[arm] = dict(
            hits=sum(flags), paired=sum(a and b for a, b in zip(flags[::2], flags[1::2])), flags=flags
        )
    return stats


def report(mode):
    fc.RUN = F
    data = fc.collect()
    arms = ["C", "F250"]
    append(data, "F250", Path("training_f/F/step-0250"), Path("training_f/mid-0250"), ("orig", "shuffle"))
    if mode == "mid":
        for step in (300, 340, 440):
            adapter = Path("training_f" if step == 300 else "training_f3") / f"F/step-{step:04d}"
            append(data, f"F{step}", adapter, REVIEW / str(step), ("orig", "shuffle"))
            arms.append(f"F{step}")
    arms.append("F")
    if mode == "final":
        append(data, "G", G, ROOT, fc.DATA)
        arms.append("G")
    lines = [
        "# " + ("F 中间权重" if mode == "mid" else "G、C 与 F") + "自动对比",
        "",
        "F 为第 504 步。自动答案匹配使用原词面与数值规则，不能当作语义正确率。原序与乱序复用同一批题。",
        "",
        "|排列|组|可答|自动匹配|引用完整|两项均通过|同页集|正确拒答|合法输出|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for order, rows in data.items():
        summary[order] = {}
        for a in arms:
            if a not in next(iter(rows.values())):
                continue
            s = fc.summary(rows, a, data["orig"])
            summary[order][a] = dict(**s, types={k: fc.summary(rows, a, data["orig"], k) for k in fc.TYPES})
            fields = [
                fc.LABELS[order],
                a,
                s["n"],
                s["match"],
                s["covered"],
                s["joint"],
                s["same_pages"],
                f"{s['refused']}/{s['insufficient']}" if s["insufficient"] else "—",
                f"{s['valid']}/{s['total']}",
            ]
            lines.append("|" + "|".join(map(str, fields)) + "|")
    matches = {a: fc.matched(data, a) for a in arms if a in ("C", "F", "G")}
    if matches["C"] != [5, 19, 1, 38] or [summary[t]["F"]["covered"] for t in ("orig", "shuffle")] != [
        36,
        38,
    ]:
        raise ValueError("基线复核失败")
    if mode == "check":
        print("C、F 原始答卷与评估配置已核对")
        return
    if mode == "final":
        lines.extend(["", "## G 的逐题变化", ""])
        for order in ["orig", "shuffle"]:
            for a in ["C", "F", "F250"]:
                for field, label in [
                    ("covered", "引用完整"),
                    ("match", "自动匹配"),
                    ("joint", "两项均通过"),
                    ("refusal", "正确拒答"),
                ]:
                    items = [r for r in data[order].values() if r["active"] == (field != "refusal")]
                    win = sum(x["G"][field] and not x[a][field] for x in items)
                    loss = sum(x[a][field] and not x["G"][field] for x in items)
                    lines.append(f"- {fc.LABELS[order]}相对 {a} 的{label}新增 {win} 题，失去 {loss} 题。")
    diag = {}
    if mode == "diag":
        diag = synthetic()
        lines = [
            "# 独立合成图表诊断",
            "",
            "同题改变图表，两次都命中目标数字或模型标签且引用有效才算整对通过。结果不计入真实论文评估。",
            "",
        ]
        for a, s in diag.items():
            lines.append(f"- {a} 单题通过 {s['hits']}/96，整对通过 {s['paired']}/48。")
    out = (REVIEW if mode == "mid" else ROOT) / ("diagnostics" if mode == "diag" else "comparison")
    result = dict(summary=summary, questions=data, matched=matches) if not diag else diag
    for ext, value in [
        (".md", "\n".join(lines) + "\n"),
        (".json", json.dumps(result, ensure_ascii=False, indent=2)),
    ]:
        temp = out.with_suffix(".tmp")
        temp.write_text(value, encoding="utf-8")
        temp.replace(out.with_suffix(ext))
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in {"mid", "check", "final", "diag"}:
        raise ValueError(mode)
    report(mode)
