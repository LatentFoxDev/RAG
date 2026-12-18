#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../training_c/env.sh"
export TZ=Asia/Shanghai
run=training_f3
export SWITCH="${SWITCH:?切换步数缺失}"
export BEGIN="${BEGIN:-$SWITCH}"
mode=dense
trainer="$run/dense_train.py"
if [[ -n "${FIXED_FROM:-}" ]]; then
    [[ "$FIXED_FROM" =~ ^[0-9]+$ && "$BEGIN" -ge "$FIXED_FROM" ]] || exit 73
    mode=batch24
    trainer="$run/v24/dense_train.py"
    sha256sum -c "$run/batch24.sha256"
fi
export TRAIN_SCRIPT="$trainer" MODE="$mode"
export PYTHONPATH="$PWD/$run:$PWD/training_f:$PWD/training_c/variant:$PWD/training_c:$src"
export TRITON_CACHE_DIR="$PWD/$run/triton"
exec 8>"$run/job.lock"
flock -n 8 || exit 75
exec 7<training_f/job.lock
flock -n 7 || exit 75
[[ "$SWITCH" =~ ^[0-9]+$ && "$BEGIN" =~ ^[0-9]+$ ]] || exit 73
[[ -s "$run/F/step-0$BEGIN/resume.pt" && ! -e "$run/F/epoch-1" ]] || exit 73
mkdir -p "$run/$mode"
tag=$(mktemp -d "$run/$mode/from-$BEGIN-XXXX")
echo "$tag" > "$run/$mode/current"
trap 'rc=$?; echo "$rc" > "$tag/exit"; echo "$(date -Iseconds) exit=$rc"' EXIT
stage() {
    echo "$1" > "$run/stage.tmp"
    mv "$run/stage.tmp" "$run/stage"
    echo "$(date -Iseconds) $1"
}
stage preflight
(cd training_c/variant && sha256sum -c followup.sha256)
sha256sum -c training_f/frozen.sha256
sha256sum -c "$run/frozen.sha256"
sha256sum -c "$run/dense.sha256"
"$py" "$run/f3_compare.py" --check > "$tag/C-check.md"
stage train
export CUDA_VISIBLE_DEVICES=0,1,2
export TRAIN_PY="$py"
"$py" -m torch.distributed.run --standalone --nproc-per-node=3 --no-python \
    bash -c 'export CUDA_VISIBLE_DEVICES="$LOCAL_RANK"; export TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$LOCAL_RANK"; exec "$TRAIN_PY" -u "$TRAIN_SCRIPT"' \
    > "$tag/train.log" 2>&1
test -s "$run/F/done.json"
# 调用核过指纹的原评估流程，三张卡分开执行四套评估。
sha256sum -c "$run/frozen.sha256"
adapter="$run/F/epoch-1"
test -s "$adapter/adapter_model.safetensors"
sha256sum "$adapter/adapter_model.safetensors" > "$run/adapter.sha256"
sha256sum -c "$run/frozen.sha256"
stage eval
evaluate() {
    local gpu="$1" variant="$2" data="$hold" dest="$run/eval-$2"
    if [[ "$variant" != orig ]]; then
        data="training_c/position-20261214/data/$variant.jsonl"
    fi
    echo "$(date -Iseconds) $variant gpu=$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$src" TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$gpu" \
        "$py" -u -m scripts.train_local_vlm eval --base "$base" --adapter "$adapter" \
        --device cuda:0 --fast-gdn --prompt-profile concise --image-position first \
        --max-image-pixels 458752 --max-new-tokens 320 --data "$data" --out "$dest" > "$dest.log" 2>&1
    test -s "$dest/metrics.json"
    wc -l "$dest/predictions.jsonl"
}
evaluate 0 orig & a=$!
evaluate 1 shuffle & b=$!
(evaluate 2 fixed; evaluate 2 multi) & c=$!
failed=0
for job in "$a" "$b" "$c"; do
    wait "$job" || failed=1
done
test "$failed" = 0
stage compare
sha256sum -c "$run/adapter.sha256"
"$py" "$run/f3_compare.py"
test -s "$run/comparison.md" && test -s "$run/comparison.json" || exit 1
stage annotate
"$py" - <<'PY'
import json
import os
from pathlib import Path

root=Path("training_f3")
config=json.loads((root/os.environ["MODE"]/"config.json").read_bytes())
note=f"从第 {config['switch']+1} 步起，改用按长度分配的混合批量，每次更新合计 {min(config['global_batches'])} 至 {max(config['global_batches'])} 条，优化器状态沿用切换前的三卡检查点。切换后按已处理样本数推进学习率，总更新次数为 {config['total']}。"
if config.get("fixed_from"):
    start=config["fixed_from"]
    counts=config["global_batches"][start-config["switch"]:]
    note=(f"第 341 至 {start} 步采用动态批量。第 {start+1} 步起全局批量改为 24，"
          f"末次实际处理 {counts[-1]} 条。两次切换均保留三卡优化器和随机状态，按样本数推进学习率。"
          f"全程共 {config['total']} 次更新。")
for ext in ("md","json"):
    path=root/f"comparison.{ext}"
    text=path.read_text()
    if ext=="md":
        text=text.replace("样本计划和学习率进度不变，", "")
        text=text.replace("优化器历史和随机状态已重置。","优化器历史和随机状态已重置。"+note)
    else:
        obj=json.loads(text)
        obj["training_note"]=obj["training_note"].replace("样本计划和学习率进度不变，", "")+note
        obj["dynamic_batch"]=config
        text=json.dumps(obj,ensure_ascii=False,indent=2)
    temp=path.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(path)
PY
stage complete
