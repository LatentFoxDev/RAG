#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../training_c/env.sh"
export TZ=Asia/Shanghai
run=training_f3
export PYTHONPATH="$PWD/$run:$PWD/training_f:$PWD/training_c/variant:$PWD/training_c:$src"
export TRITON_CACHE_DIR="$PWD/$run/triton"
export RESUME_STEP="${RESUME_STEP:-300}"
exec 8>"$run/job.lock"
flock -n 8 || exit 75
exec 7<training_f/job.lock
flock -n 7 || exit 75
[[ "$RESUME_STEP" =~ ^[0-9]+$ ]] || exit 73
if [[ "$RESUME_STEP" == 300 ]]; then
    [[ ! -e "$run/F" ]] || exit 73
else
    [[ -s "$run/F/step-0$RESUME_STEP/resume.pt" && ! -e "$run/F/epoch-1" ]] || exit 73
fi
tag="$run/from-$RESUME_STEP"
mkdir "$tag"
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
"$py" "$run/f3_compare.py" --check > "$tag/C-check.md"
stage train
export CUDA_VISIBLE_DEVICES=0,1,2
export TRAIN_PY="$py"
"$py" -m torch.distributed.run --standalone --nproc-per-node=3 --no-python \
    bash -c 'export CUDA_VISIBLE_DEVICES="$LOCAL_RANK"; export TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$LOCAL_RANK"; exec "$TRAIN_PY" -u training_f3/f3_train.py' \
    > "$tag/train.log" 2>&1
test -s "$run/F/done.json"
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
stage complete
