#!/usr/bin/env bash
# Previously viewed QASPER train holdout: exploratory generalization check only.
set -euo pipefail
EXP=/aiarena/gpfs/ResearchAgent-QASPER-TEXT-PAIR-20261102-v1
PROJECT="$EXP/project"
PRIOR=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PREV=/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491
PYTHON="$PREV/.venv/bin/python"
RUNS="$EXP/runs-v1"
OUTPUT="$EXP/holdout-v1"
DATA="$PREV/inputs/qasper-v0.3"
BUNDLE="$PREV/inputs/qasper-diagnostic-train"
TOKENIZER="$PREV/models/multilingual-minilm-e8f8c211/tokenizer.json"
REF="$PRIOR/project/artifacts/qasper-domain-heldout-reference-20261102-v1"
PAIRS="$PRIOR/project/artifacts/qasper-domain-train-20261102-v1/random.jsonl"
BASE="$PRIOR/qasper-domain-heldout-v1/eval-random"
test -f "$RUNS/frozen-selection.json"
test -f "$BASE/summary.json"
if [[ -e "$OUTPUT" ]]; then echo "保留集输出已存在，拒绝覆盖" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJECT"
cd "$PROJECT"
mkdir "$OUTPUT"
LAUNCH=("$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 --module)
COMMON=(--bundle "$BUNDLE" --dataset-dir "$DATA" --training-pairs "$PAIRS" --reference "$REF" \
        --tokenizer-json "$TOKENIZER" --batch-size 2)
for name in random_bce random_ranknet mixed_bce; do
  test -f "$RUNS/eval-$name/epoch_verification.json"
  echo "开始已观察过的 QASPER 内部保留集探索：$name"
  "${LAUNCH[@]}" research_agent.learning.qasper_domain_eval "${COMMON[@]}" \
    --model "$RUNS/train-$name/model" --output "$OUTPUT/eval-$name"
  "$PYTHON" -m research_agent.learning.qasper_domain_compare --before "$BASE" \
    --after "$OUTPUT/eval-$name" --output "$OUTPUT/compare-start-$name"
done
for other in random_ranknet mixed_bce; do
  "$PYTHON" -m research_agent.learning.qasper_domain_compare --before "$OUTPUT/eval-random_bce" \
    --after "$OUTPUT/eval-$other" --output "$OUTPUT/compare-random_bce-$other"
done
echo "QASPER 内部保留集探索完成。"
