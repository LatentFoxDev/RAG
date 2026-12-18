#!/usr/bin/env bash
# 从核验到压测，再到独立训练进程。若已手动生成长度表则核对内容后复用。
set -euo pipefail
source "$(dirname "$0")/../training_c/env.sh"
export PYTHONPATH="$PWD/training_f:$PWD/training_c/variant:$PWD/training_c:$src"
export TZ=Asia/Shanghai
exec 9>training_f/launch.lock
flock -n 9 || exit 75
[[ ! -e training_f/F && ! -e training_f/pressure.json && ! -e training_f/exit ]] || exit 73
if [[ ! -s training_f/audit.json ]]; then
    "$py" -u training_f/f_check.py >training_f/check.log 2>&1
fi
"$py" -c 'import json; d=json.load(open("training_f/audit.json")); assert len(d["shuffled_sizes"]) == d["counts"]["real_top8"] == 2620'
echo "$(date -Iseconds) probe"
"$py" -u training_f/f_probe.py >training_f/probe.log 2>&1
sha256sum training_f/*.py training_f/{run_f,start_f}.sh training_f/{pressure,audit}.json \
    training_c/position_eval.py training_c/C/{order,training-config}.json training_c/C16-sizes.json \
    > training_f/frozen.sha256
exec bash training_f/run_f.sh
