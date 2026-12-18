#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../training_c/env.sh"
export TZ=Asia/Shanghai
run=training_g
exec 8>"$run/job.lock"
flock -n 8 || exit 75
export PYTHONPATH="$PWD/$run:$PWD/training_f3/v24:$PWD/training_f3:$PWD/training_f:$PWD/training_c/variant:$PWD/training_c:$src"
export TRITON_CACHE_DIR="$PWD/training_f3/triton" TRAIN_PY="$py"
mode=${1:-start}
[[ "$mode" == start || "$mode" == resume || "$mode" == eval ]] || exit 64
if [[ "$mode" == start ]]; then
    [[ ! -e "$run/G" ]]
    mkdir "$run/G"
elif [[ "$mode" == resume ]]; then
    [[ "${G_RESUME:-}" =~ ^[1-9][0-9]*$ && ! -e "$run/G/done.json" ]]
fi
stage(){
    echo "$1" > "$run/stage.tmp"
    mv "$run/stage.tmp" "$run/stage"
    echo "$(date -Iseconds) $1"
}
trap 'rc=$?; echo "$rc" > "$run/exit"; if ((rc)); then echo "failed $(cat "$run/stage")" > "$run/stage"; fi; echo "$(date -Iseconds) exit=$rc"' EXIT
stage preflight
sha256sum -c "$run/frozen.sha256"
sha256sum -c training_f/frozen.sha256
# G 从基座开始，只复用三卡训练代码。历史 F300 适配器单独归档。
grep -E '  training_f3/f3_(plan|train)\.py$' training_f3/frozen.sha256 | sha256sum -c -
sha256sum -c training_f3/dense.sha256
sha256sum -c training_f3/batch24.sha256
(cd training_c/variant && sha256sum -c followup.sha256)
"$py" "$run/g_compare.py" check
if [[ "$mode" != eval ]]; then
    stage pressure
    export CUDA_VISIBLE_DEVICES=0,1,2
    "$py" -m torch.distributed.run --standalone --nproc-per-node=3 --no-python \
      bash -c 'export CUDA_VISIBLE_DEVICES="$LOCAL_RANK" TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$LOCAL_RANK"; exec "$TRAIN_PY" -u training_g/g_train.py' \
      > "$run/train-${G_RESUME:-0}.log" 2>&1
fi
test -s "$run/G/done.json"
test -s "$run/pressure.json"
adapter="$run/G/epoch-1"
"$py" - <<'PY'
from g_data import ROOT,sha
import json
report=json.loads((ROOT/"G/done.json").read_bytes())
assert (report["steps"],report["seen"])==(348,8344)
assert report["sha256"]==sha((ROOT/"G/epoch-1/adapter_model.safetensors").read_bytes())
PY
sha256sum -c "$run/frozen.sha256"
evaluate(){
    local gpu=$1 name=$2 data=$3 weights=$4 out="$run/$2"
    echo "$(date -Iseconds) gpu=$gpu $name"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$src" TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$gpu" \
      "$py" -u -m scripts.train_local_vlm eval --base "$base" --adapter "$weights" \
      --device cuda:0 --fast-gdn --prompt-profile concise --image-position first \
      --max-image-pixels 458752 --max-new-tokens 320 --data "$data" --out "$out" > "$out.log" 2>&1
    test -s "$out/metrics.json"
    test "$(wc -l < "$out/predictions.jsonl")" = "$(wc -l < "$data")"
}
join_jobs(){
    local failed=0
    for pid in "$@"; do wait "$pid" || failed=1; done
    test "$failed" = 0
}
stage eval
pos=training_c/position-20261214/data
evaluate 0 eval-orig "$hold" "$adapter" & a=$!
evaluate 1 eval-shuffle "$pos/shuffle.jsonl" "$adapter" & b=$!
(evaluate 2 eval-fixed "$pos/fixed.jsonl" "$adapter"; evaluate 2 eval-multi "$pos/multi.jsonl" "$adapter") & c=$!
join_jobs "$a" "$b" "$c"
stage compare
"$py" "$run/g_compare.py" final
test -s "$run/comparison.md"
stage diagnostic
evaluate 0 diag-C "$run/hold.jsonl" training_c/C/epoch-1 & a=$!
evaluate 1 diag-F "$run/hold.jsonl" training_f3/F/epoch-1 & b=$!
evaluate 2 diag-G "$run/hold.jsonl" "$adapter" & c=$!
join_jobs "$a" "$b" "$c"
"$py" "$run/g_compare.py" diag
test -s "$run/diagnostics.md"
stage complete
