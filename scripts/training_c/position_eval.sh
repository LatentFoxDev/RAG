#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
run=training_c/position-20261214
mkdir "$run"
trap 'echo $? > "$run/exit"' EXIT
"$py" training_c/position_eval.py "$hold" "$run/data"
echo 'c5581f1f96f59af5f899a8cb53a1f943105dd6a822627f46295c074a643893c6  training_c/C/epoch-1/adapter_model.safetensors' | sha256sum -c -
echo 'a7cec6fc110970f05c9e3f5f8eb1d0923204ff461b108e60bfee79fc2ca2bb88  training_c/E/epoch-1/adapter_model.safetensors' | sha256sum -c -
for variant in shuffle fixed; do
    for group in C E; do
        dest="$run/$variant-$group"
        echo "$(date -Iseconds) $variant $group"
        "$py" -u -m scripts.train_local_vlm eval --base "$base" \
            --adapter "training_c/$group/epoch-1" --device cuda:0 --fast-gdn \
            --prompt-profile concise --image-position first --max-image-pixels 458752 --max-new-tokens 320 \
            --data "$run/data/$variant.jsonl" --out "$dest" > "$dest.log" 2>&1
        test -s "$dest/metrics.json"
        wc -l "$dest/predictions.jsonl"
    done
done
date -Iseconds
