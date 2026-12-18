"""一次性串行实验。C 结束并通过评估完整性检查后才执行 E，再按同一条件评估 E。"""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from evidence_rank import DATA_SHA, RUN

ROOT = Path("training_c")
CODE = Path(__file__).resolve().parent
HOLD_SHA = "abb3b21b86fb7e03056c8fa2b04a6c1056d906556021db077df7963e0f9aeff3"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, doc):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def stage(name, **extra):
    event = dict(stage=name, time=time.strftime("%Y-%m-%d %H:%M:%S %z"), pid=os.getpid(), **extra)
    print(json.dumps(event, ensure_ascii=False), flush=True)
    write(RUN / "status.json", event)
    with (RUN / "events.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(event, ensure_ascii=False), file=f)


def wait_c():
    stage("waiting_for_C")
    marker = ROOT / "start_c.exit"
    pid = int((ROOT / "start_c.pid").read_text())
    require(pid > 1, "C 组进程号无效")
    while not marker.exists() or not marker.stat().st_size:
        # 主进程正常结束时写出退出码。缺失退出码时不能用中间权重代替。
        if not Path(f"/proc/{pid}").exists():
            time.sleep(2)
            require(marker.exists() and marker.stat().st_size, "C 组已退出但无完成标志")
            break
        time.sleep(20)
    require(
        marker.read_text().strip() == "0" and (ROOT / "stage").read_text().strip() == "complete",
        "C 组未成功结束",
    )


def check_training(group):
    folder = ROOT / group
    config = read(folder / "training-config.json")
    done = read(folder / "done.json")
    history = lines(folder / "steps.jsonl")
    require(
        config["data"]["sha256"] == DATA_SHA
        and config["data"]["rows"] == 7864
        and config["data"]["hold_sha256"] == HOLD_SHA
        and config["data"]["hold_overlap"] == 0
        and not config["data"]["preview"]
        and config["adapter"] is None
        and config["effective_batch"] == 16,
        f"{group} 训练集或基座有误",
    )
    require(done["seen"] == 7864 and done["steps"] == len(history) == 492, f"{group} 样本未完成")
    for i, row in enumerate(history, 1):
        require(
            row["step"] == i
            and row["seen"] == min(i * 16, 7864)
            and sum(row["microbatches"]) == (16 if i < 492 else 8)
            and math.isfinite(row["loss"])
            and math.isfinite(row["grad_norm"]),
            f"{group} 第 {i} 步异常",
        )
    adapter = folder / "epoch-1"
    info = read(adapter / "adapter_config.json")
    require(
        info["peft_type"] == "LORA"
        and Path(info["base_model_name_or_path"]).resolve() == Path(os.environ["BASE"]).resolve(),
        "适配器基座不一致",
    )
    if group == "E":
        require(
            config["rank"] == read(RUN / "ranks.json")["ranks"] and info["rank_pattern"], "E 组未采用分层秩"
        )
        require(sha(folder / "order.json") == sha(ROOT / "C/order.json"), "训练顺序不一致")
    from safetensors import safe_open

    path = adapter / "adapter_model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = list(weights.keys())
        require(all("language_model.layers." in k and ".lora_" in k for k in keys), "权重范围错误")
        require(sum(math.prod(weights.get_slice(k).get_shape()) for k in keys) == 16_819_200, "权重数量有误")
    print(group, "adapter_sha256", sha(path), flush=True)
    return adapter


def report(folder, adapter, reference, gold):
    config = read(folder / "run-config.json")
    expected = {**reference, "adapter": str(adapter.resolve()) if adapter else None}
    require(
        config == expected and config["data_sha256"] == HOLD_SHA and config["rows"] == 60,
        "推理设置与 A 组不一致",
    )
    stats = read(folder / "metrics.json")
    rows = lines(folder / "predictions.jsonl")
    counts = stats["counts"]["all"]
    require(stats["data_sha256"] == HOLD_SHA and counts["n"] == len(rows) == len(gold) == 60, "评估不完整")
    require(len({r["id"] for r in rows}) == 60, "评估题号重复")
    coverage = 0
    for row, target in zip(rows, gold, strict=True):
        require(row["id"] == target["id"] and row["gold"] == target["target"], "评估顺序或目标不一致")
        if target["target"]["status"] == "answerable":
            cites = set(row.get("citations", []))
            groups = target["gold_source_groups"]
            coverage += int(
                bool(groups)
                and all(cites.intersection(g) for g in groups)
                and not row.get("rejected_claims", 0)
            )
    require(
        stats["counts"]["answer:answerable"]["n"] == 50 and stats["counts"]["answer:insufficient"]["n"] == 10,
        "评估分组异常",
    )
    return dict(
        total=60,
        json_valid=counts.get("json_valid", 0),
        answerable=50,
        full_citation_coverage=coverage,
        insufficient=10,
        safe_refusal=counts.get("safe_refusal", 0),
        overanswer=counts.get("overanswer", 0),
        predictions_sha256=sha(folder / "predictions.jsonl"),
    )


def run(name, *args):
    stage(name)
    with (RUN / f"{name}.log").open("x") as log:
        subprocess.run([sys.executable, "-u", *args], check=True, stdout=log, stderr=subprocess.STDOUT)


def evaluate(group, adapter, reference, gold):
    out = RUN / f"eval-{group}"
    run(
        f"eval_{group}",
        "-m",
        "scripts.train_local_vlm",
        "eval",
        "--base",
        os.environ["BASE"],
        "--adapter",
        str(adapter),
        "--data",
        os.environ["HOLD"],
        "--device",
        "cuda:0",
        "--fast-gdn",
        "--prompt-profile",
        "concise",
        "--image-position",
        "first",
        "--max-image-pixels",
        "458752",
        "--max-new-tokens",
        "320",
        "--out",
        str(out),
    )
    result = report(out, adapter, reference, gold)
    stage(f"eval_{group}_verified", **result)
    return result


def baseline():
    hold = Path(os.environ["HOLD"])
    require(sha(hold) == HOLD_SHA and sha(Path("C16.jsonl")) == DATA_SHA, "评估集或训练集发生变化")
    gold = lines(hold)
    ref = read(ROOT / "A/run-config.json")
    require(ref["base"] == str(Path(os.environ["BASE"]).resolve()) and ref["adapter"] is None, "A 组配置异常")
    metrics = report(ROOT / "A", None, ref, gold)
    return ref, gold, metrics


def execute():
    wait_c()
    stage("check_C")
    adapter = check_training("C")
    ref, gold, a = baseline()
    summary = {"A": a, "C": evaluate("C", adapter, ref, gold)}
    write(RUN / "comparison.json", summary)
    run("calibrate_E", str(CODE / "evidence_rank.py"))
    plan = read(RUN / "ranks.json")
    require(
        plan["data"] == DATA_SHA and len(plan["cases"]) == 32 and len(plan["ranks"]) == 24, "校准结果无效"
    )
    run("train_E", str(CODE / "train16.py"), "train-e")
    stage("check_E")
    adapter = check_training("E")
    summary["E"] = evaluate("E", adapter, ref, gold)
    write(RUN / "comparison.json", summary)
    stage("complete")


if __name__ == "__main__":
    # 原子占用专属目录，防止重复提交或覆盖已有权重。
    RUN.mkdir()
    try:
        require(not (ROOT / "E").exists(), "E 组目录已存在，停止重复训练")
        execute()
    except BaseException as exc:
        current = read(RUN / "status.json")["stage"] if (RUN / "status.json").exists() else "init"
        stage("failed", during=current, reason=str(exc)[:500])
        raise
