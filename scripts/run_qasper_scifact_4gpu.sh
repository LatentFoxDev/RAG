#!/usr/bin/env bash
# Previously examined SciFact development data; exploratory transfer, not a clean test.
set -euo pipefail
EXP=/aiarena/gpfs/ResearchAgent-QASPER-TEXT-PAIR-20261102-v1
PROJECT="$EXP/project"
PRIOR=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PREV=/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491
PYTHON="$PREV/.venv/bin/python"
RUNS="$EXP/runs-v1"
REFERENCE="$EXP/data/qasper-scifact-reference-20261102-v1"
OUTPUT="$EXP/scifact-transfer-v1"
test -f "$RUNS/frozen-selection.json"
test -f "$REFERENCE/candidates.jsonl"
if [[ -e "$OUTPUT" ]]; then echo "SciFact 输出已存在，拒绝覆盖" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJECT"
cd "$PROJECT"
mkdir "$OUTPUT"
LAUNCH=("$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 --module)
for name in pretrained starting_model random_bce random_ranknet mixed_bce; do
  case "$name" in
    pretrained) model="$PREV/models/bge-reranker-v2-m3-953dc6f6" ;;
    starting_model) model="$PRIOR/qasper-domain-runs-v1/train-random/model" ;;
    *) model="$RUNS/train-$name/model" ;;
  esac
  echo "开始 SciFact 固定候选探索：$name"
  "${LAUNCH[@]}" research_agent.learning.qasper_scifact_eval evaluate \
    --reference "$REFERENCE" --model "$model" --output "$OUTPUT/eval-$name" --batch-size 2
done
for other in random_bce random_ranknet mixed_bce; do
  "$PYTHON" -m research_agent.learning.qasper_scifact_eval compare --before "$OUTPUT/eval-starting_model" \
    --after "$OUTPUT/eval-$other" --output "$OUTPUT/compare-starting_model-$other"
done
echo "SciFact 外部探索对照完成。"
if [[ "${RESEARCH_RUN_CHINESE_EVAL:-1}" == 1 ]]; then
  bash "$PROJECT/scripts/run_qasper_t2_4gpu.sh"
fi
