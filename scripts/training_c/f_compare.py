"""根据同一批固定证据，对 C/F 的原序、乱序、保号及跨页重复测量做配对比较。"""

import hashlib
import json
import os
import sys
from pathlib import Path

RUN = Path("training_f")
POS = Path("training_c/position-20261214")
DATA = {
    "orig": "abb3b21b86fb7e03056c8fa2b04a6c1056d906556021db077df7963e0f9aeff3",
    "shuffle": "d8d75c5e5e17007c61be77ac0431e064bb10bc7269f479a782f87026ac7e9303",
    "fixed": "56dd4cc5148e91ab6e6f5e35f19d7d3c2597e907ff510e49adfd590f1cbd8305",
    "multi": "576593948bbf8b927f18ca5d880db329bc55222fdca69715d1722f8dace1e572",
}
BASELINE = {
    "orig": "80f4a2875df299540b0a2fd2d5194bdcdbe9eaf4668143b02b98b55c1f8760ce",
    "shuffle": "798dec16b12683c0b878b24ea37423177ae2b2ff719a5e7ac47636f39b578e7d",
    "fixed": "b924d5cdf24cfaf110908656d041259202814c9bda1ae1b4d0a7c56df08eba94",
    "multi": "715fee461b2ed59b59a43a132cf4e14afac84ad8c34ab829d7bdeeafe16b79ab",
}
LABELS = {
    "orig": "原序",
    "shuffle": "乱序一",
    "fixed": "乱序一保号",
    "extra1": "跨页乱序二",
    "extra2": "跨页乱序三",
}
TYPES = {"text": "文字", "figure": "读图", "table": "表格", "multipage": "跨页"}


def read(path, expected=None):
    raw = path.read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"文件指纹不符 {path}")
    return [json.loads(line) for line in raw.splitlines()]


def score(q, p, original):
    if (p["id"], p["question"], p["gold"]) != (q["id"], q["payload"]["question"], q["target"]):
        raise ValueError(q["id"])
    scores = p["scores"]
    refs = set(p.get("citations") or [])
    groups = q["gold_source_groups"]
    active = q["target"]["status"] == "answerable"
    covered = (
        active and bool(groups) and all(refs.intersection(g) for g in groups) and not p.get("rejected_claims")
    )
    hit = active and bool(scores.get("answer_correct"))
    remap = {s["image_sha256"]: s["source_id"] for s in original["payload"]["sources"]}
    order = {s["source_id"]: remap[s["image_sha256"]] for s in q["payload"]["sources"]}
    if len(remap) != 8 or set(order.values()) != set(remap.values()) or not refs.issubset(order):
        raise ValueError(q["id"])
    pages = sorted(order[k] for k in refs)
    return dict(
        answer=(p.get("answer") or "").strip(),
        citations=sorted(refs),
        pages=pages,
        first=next(iter(order.values())),
        valid=bool(scores["json_valid"]),
        match=hit,
        covered=covered,
        joint=hit and covered,
        refusal=bool(scores.get("safe_refusal")),
        rejected=p.get("rejected_claims", 0),
    )


def collect(check=False):
    results = {key: {} for key in LABELS}
    for variant, digest in DATA.items():
        data = Path(os.environ["HOLD"]) if variant == "orig" else POS / "data" / f"{variant}.jsonl"
        questions = read(data, digest)
        if variant == "orig":
            originals = {q["id"]: q for q in questions}
        cdir = Path("training_c/sequence/eval-C") if variant == "orig" else POS / f"{variant}-C"
        fdir = RUN / f"eval-{variant}"
        cfg = json.loads((cdir / "run-config.json").read_bytes())
        if cfg["data_sha256"] != digest or cfg["rows"] != len(questions):
            raise ValueError(variant)
        c = read(cdir / "predictions.jsonl", BASELINE[variant])
        if not check:
            fcfg = json.loads((fdir / "run-config.json").read_bytes())
            if fcfg != dict(cfg, adapter=str((RUN / "F/epoch-1").resolve())):
                raise ValueError(f"F 评估配置不同 {variant}")
            f = read(fdir / "predictions.jsonl")
        for i, (q, pc) in enumerate(zip(questions, c, strict=True)):
            mode, key = q["id"].split("~") if variant == "multi" else (variant, q["id"])
            if mode == "fixed-m":
                mode = "fixed"
            orig = originals[key]
            if key in results[mode]:
                raise ValueError(key)
            item = dict(
                type=q["origin"],
                active=q["target"]["status"] == "answerable",
                C=score(q, pc, orig),
                question=pc["question"],
                required=orig.get("required_points", []),
                groups=orig["gold_source_groups"],
            )
            if not check:
                if len(f) != len(c):
                    raise ValueError(variant)
                item["F"] = score(q, f[i], orig)
            results[mode][key] = item
    if [len(r) for r in results.values()] != [60, 60, 30, 10, 10]:
        raise ValueError("评估不完整")
    return results


def summary(rows, arm, orig, kind=None):
    selected = [k for k, r in rows.items() if kind is None or r["type"] == kind]
    active = [k for k in selected if rows[k]["active"]]
    no = [k for k in selected if not rows[k]["active"]]
    summary = {field: sum(rows[k][arm][field] for k in active) for field in ("match", "covered", "joint")}
    summary.update(
        n=len(active),
        insufficient=len(no),
        refused=sum(rows[k][arm]["refusal"] for k in no),
        valid=sum(rows[k][arm]["valid"] for k in selected),
        total=len(selected),
        same_pages=sum(rows[k][arm]["pages"] == orig[k][arm]["pages"] for k in active),
        same_answer=sum(rows[k][arm]["answer"] == orig[k][arm]["answer"] for k in active),
    )
    return summary


def matched(data, arm):
    hits = []
    for k, row in data["orig"].items():
        if row["type"] != "multipage" or not all(row["groups"]):
            continue
        choices = [data[t][k][arm] for t in ("shuffle", "extra1", "extra2")]
        if len({x["first"] for x in choices}) != 3:
            raise ValueError(k)
        for x in choices:
            s = x["first"]
            if s not in sum(row["groups"], []):
                hits.append((s in x["pages"], sum(s in y["pages"] for y in choices if x is not y)))
    return [sum(a for a, b in hits), len(hits), sum(b for a, b in hits), 2 * len(hits)]


def report(data, arms):
    totals = {}
    lines = [
        "# F 与 C 的自动配对评估",
        "",
        "答案匹配沿用冻结的词面与数值规则，与逐题语义评分分开。引用覆盖要求命中每组必需页面，且没有被拒绝的断言。原序与首次乱序各有 50 道可答题，其中 3 道缺必要证据。10 道拒答题单计。保号覆盖读图、表格和跨页，后两次只测跨页。重复排列不能作为独立样本。",
        "",
        "|排列|分组|可答|答案匹配|引用完整|两者兼具|与原序同页集|答文不变|正确拒答|合法 JSON|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in data.items():
        totals[name] = {}
        for arm in arms:
            s = summary(rows, arm, data["orig"])
            totals[name][arm] = s
            s["by_type"] = {t: summary(rows, arm, data["orig"], t) for t in TYPES}
            refusal = f"{s['refused']}/{s['insufficient']}" if s["insufficient"] else "—"
            fields = [
                LABELS[name],
                arm,
                *[s[k] for k in ("n", "match", "covered", "joint", "same_pages", "same_answer")],
                refusal,
                f"{s['valid']}/{s['total']}",
            ]
            lines.append("|" + "|".join(map(str, fields)) + "|")
    lines.extend(["", "## 同一未标注候选页的被引次数", ""])
    for arm in arms:
        a, n, b, m = matched(data, arm)
        lines.append(f"- {arm} 组排首位时 {a}/{n}，同页移到后面时 {b}/{m}。")
    if "F" in arms:
        lines.extend(["", "## F 相对 C 的变化", ""])
        for name, rows in data.items():
            for title, field in (("引用完整", "covered"), ("答案匹配", "match"), ("两者兼具", "joint")):
                wins = [k for k, r in rows.items() if r["F"][field] and not r["C"][field]]
                losses = [k for k, r in rows.items() if r["C"][field] and not r["F"][field]]
                lines.append(
                    f"- {LABELS[name]}的{title}净变化 {len(wins) - len(losses):+d} 题，新增 {len(wins)} 题，失去 {len(losses)} 题。"
                )
        lines.extend(["", "## 各题型引用完整数", "", "|排列|题型|题数|C|F|", "|---|---|---|---|---|"])
        for name, result in totals.items():
            for t, label in TYPES.items():
                c, f = [result[a]["by_type"][t] for a in arms]
                if c["n"]:
                    lines.append(f"|{LABELS[name]}|{label}|{c['n']}|{c['covered']}|{f['covered']}|")
    return dict(summary=totals, matched={a: matched(data, a) for a in arms}, questions=data), "\n".join(
        lines
    ) + "\n"


if __name__ == "__main__":
    check = sys.argv[1:] == ["--check"]
    payload, text = report(collect(check), "C" if check else "CF")
    base = payload["summary"]
    if (
        [base[n]["C"]["covered"] for n in LABELS] != [37, 34, 19, 4, 4]
        or payload["matched"]["C"] != [5, 19, 1, 38]
        or base["orig"]["C"]["match"] != 7
    ):
        raise ValueError("C 组复算失败")
    if not check:
        for ext, content in [("json", json.dumps(payload, ensure_ascii=False, indent=2)), ("md", text)]:
            path = RUN / f"comparison.{ext}"
            path.with_suffix(".tmp").write_text(content, encoding="utf-8")
            path.with_suffix(".tmp").replace(path)
    print(text)
