#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 8>training_c/start_c.lock
flock -n 8 || exit 75
trap 'echo $? > training_c/start_c.exit' EXIT
stage() {
    echo "$(date --iso-8601=seconds) $1"
    echo "$1" >training_c/stage
}
wait_job() {
    while [[ ! -s "$1.exit" ]]; do
        if ! kill -0 "$(cat "$1.pid")" 2>/dev/null; then
            sleep 2
            [[ -s "$1.exit" ]] || { echo "任务已退出且没有成功标记 $1"; return 1; }
        fi
        sleep 10
    done
    [[ "$(cat "$1.exit")" == 0 ]] || { echo "上游任务失败 $1"; return 1; }
}
stage wait_retrieval
while [[ ! -s training_c/retrieve.exit ]]; do
    kill -0 "$(cat training_c/construct.pid)" 2>/dev/null || { sleep 2; [[ -s training_c/retrieve.exit ]] || exit 1; }
    sleep 15
done
[[ "$(cat training_c/retrieve.exit)" == 0 ]]
stage validate
PYTHONPATH="$PWD:$PWD/src" "$py" -u training_c/freeze.py
stage count_tokens
"$py" -u training_c/sizes.py C16
wait_job training_c/eval_a
stage pressure
"$py" -u training_c/train16.py probe
stage train_c
"$py" -u training_c/train16.py train
stage complete
