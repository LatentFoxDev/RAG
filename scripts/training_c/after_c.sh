#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 7>training_c/after_c.lock
flock -n 7 || exit 75
if [[ -e training_c/sequence || -e training_c/E ]]; then
    echo "已有后续实验，拒绝重复提交" >&2
    exit 73
fi
trap 'echo $? > training_c/after_c.exit' EXIT
code="$PWD/training_c/variant"
export PYTHONPATH="$code:$PWD/training_c:$src"
export TZ=Asia/Shanghai
(cd "$code" && sha256sum -c followup.sha256)
"$py" -u "$code/followup.py"
