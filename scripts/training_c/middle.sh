#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 9>training_c/middle.lock
flock -n 9 || exit 75
trap 'echo $? > training_c/middle.exit' EXIT
export PYTHONPATH="$PWD/src:/aiarena/gpfs/ResearchAgent-LocalVLM-20261202/inputs/compact-focus-v6/offline-audited-fusion-v64/encoder/deps"
(cd src && "$py" -u ../training_c/middle.py)
