#!/usr/bin/env bash
# 在已完成 C 训练和位置评估的实验目录中运行。脚本和输出均在独立目录。
set -euo pipefail
source "$(dirname "$0")/../training_c/env.sh"
run=training_f
export TZ=Asia/Shanghai
export PYTHONPATH="$PWD/$run:$PWD/training_c/variant:$PWD/training_c:$src"
exec 8>"$run/job.lock"
flock -n 8 || exit 75
[[ ! -e "$run/F" && ! -e "$run/exit" ]] || exit 73
stage() {
    printf '%s\n' "$1" > "$run/stage.tmp"
    mv "$run/stage.tmp" "$run/stage"
    echo "$(date -Iseconds) $1"
}
finish() {
    rc=$?
    echo "$rc" > "$run/exit"
    echo "$(date -Iseconds) exit=$rc"
}
trap finish EXIT
stage preflight
(cd training_c/variant && sha256sum -c followup.sha256)
sha256sum -c "$run/frozen.sha256"
"$py" "$run/f_compare.py" --check > "$run/C-check.md"
test -s "$run/pressure.json"
stage train
"$py" -u "$run/f_train.py" > "$run/train.log" 2>&1
test -s "$run/F/done.json"
adapter="$run/F/epoch-1"
test -s "$adapter/adapter_model.safetensors"
sha256sum "$adapter/adapter_model.safetensors" > "$run/adapter.sha256"
sha256sum -c "$run/frozen.sha256"
export PYTHONPATH="$src"
for variant in orig shuffle fixed multi; do
    stage "eval-$variant"
    data="$hold"
    if [[ "$variant" != orig ]]; then
        data="training_c/position-20261214/data/$variant.jsonl"
    fi
    dest="$run/eval-$variant"
    "$py" -u -m scripts.train_local_vlm eval --base "$base" \
        --adapter "$adapter" --device cuda:0 --fast-gdn --prompt-profile concise \
        --image-position first --max-image-pixels 458752 --max-new-tokens 320 \
        --data "$data" --out "$dest" > "$dest.log" 2>&1
    test -s "$dest/metrics.json"
    wc -l "$dest/predictions.jsonl"
done
stage compare
sha256sum -c "$run/adapter.sha256"
"$py" "$run/f_compare.py"
test -s "$run/comparison.md" && test -s "$run/comparison.json" || exit 1
stage complete
