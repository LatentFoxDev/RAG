#!/usr/bin/env bash
set -euo pipefail
EXP_ROOT="/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1"
PROJECT="$EXP_ROOT/project"
PREVIOUS="/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491"
PYTHON="$PREVIOUS/.venv/bin/python"
DATA="$PREVIOUS/inputs/qasper-v0.3"
BUNDLE="$PREVIOUS/inputs/qasper-diagnostic-train"
TOKENIZER="$PREVIOUS/models/multilingual-minilm-e8f8c211/tokenizer.json"
BASE="$PREVIOUS/models/bge-reranker-v2-m3-953dc6f6"
RUNS="$EXP_ROOT/qasper-domain-runs-v1"
HARD="$RUNS/train-hard/checkpoints/checkpoint-688"
HARD_AUDIT="$RUNS/eval-hard-recovered/recovery-audit.json"
REF="$PROJECT/artifacts/qasper-domain-heldout-reference-20261102-v1"
PAIRS="$PROJECT/artifacts/qasper-domain-train-20261102-v1/random.jsonl"
OUTPUT="$EXP_ROOT/qasper-domain-heldout-v1"
for path in "$RUNS/train-random/training_report.json" "$HARD_AUDIT" \
            "$RUNS/eval-random/epoch_verification.json" "$HARD/model.safetensors" \
            "$REF/candidates.jsonl" "$PAIRS"; do
  test -f "$path" || { echo "缺少已验证的输入：$path" >&2; exit 2; }
done
if [[ -e "$OUTPUT" ]]; then echo "保留集输出已存在，拒绝覆盖" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJECT"
cd "$PROJECT"
"$PYTHON" -c 'import json,sys; from pathlib import Path; from research_agent.learning.qasper_hybrid_ce_study import model_identity; a=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")); assert a["status"] == "passed" and a["checkpoint_identity"] == model_identity(Path(sys.argv[2]))' "$HARD_AUDIT" "$HARD"
mkdir "$OUTPUT"
"$PYTHON" -c 'import json,sys; from pathlib import Path; from research_agent.learning.qasper_hybrid_ce_study import model_identity; out=Path(sys.argv[1]); models=[model_identity(Path(x)) for x in sys.argv[2:]]; (out/"frozen-models.json").write_text(json.dumps(models,indent=2),encoding="utf-8")' \
  "$OUTPUT" "$BASE" "$RUNS/train-random/model" "$HARD"
LAUNCH=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 --module)
COMMON=(--bundle "$BUNDLE" --dataset-dir "$DATA" --training-pairs "$PAIRS" --reference "$REF" \
        --tokenizer-json "$TOKENIZER" --batch-size 2)
for variant in base random hard; do
  if [[ "$variant" == base ]]; then model="$BASE"; elif [[ "$variant" == hard ]]; then model="$HARD"; else model="$RUNS/train-$variant/model"; fi
  echo "开始固定候选内部保留评估：$variant"
  "${LAUNCH[@]}" research_agent.learning.qasper_domain_eval "${COMMON[@]}" --model "$model" --output "$OUTPUT/eval-$variant"
done
for comparison in base-random base-hard random-hard; do
  before="${comparison%-*}"
  after="${comparison#*-}"
  "$PYTHON" -m research_agent.learning.qasper_domain_compare \
    --before "$OUTPUT/eval-$before" --after "$OUTPUT/eval-$after" --output "$OUTPUT/compare-$comparison"
done
echo "QASPER 按论文隔离的内部保留评估完成。"
