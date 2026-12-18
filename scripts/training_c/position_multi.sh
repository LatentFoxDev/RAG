#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
run=training_c/position-20261214
mkdir "$run/additional"
trap 'echo $? > "$run/additional/exit"' EXIT
"$py" training_c/position_multi.py
while [[ ! -s "$run/exit" ]]; do
    if ! kill -0 "$(cat training_c/position.pid)" 2>/dev/null; then
        sleep 1
        test -s "$run/exit" || exit 1
    fi
    sleep 5
done
[[ "$(cat "$run/exit")" == 0 ]]
for group in C E; do
    dest="$run/multi-$group"
    echo "$(date -Iseconds) $group"
    "$py" -u -m scripts.train_local_vlm eval --base "$base" --adapter "training_c/$group/epoch-1" \
        --device cuda:0 --fast-gdn --prompt-profile concise --image-position first \
        --max-image-pixels 458752 --max-new-tokens 320 --data "$run/data/multi.jsonl" \
        --out "$dest" > "$dest.log" 2>&1
    test -s "$dest/metrics.json"
    wc -l "$dest/predictions.jsonl"
done
date -Iseconds
