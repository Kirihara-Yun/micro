#!/usr/bin/env bash
set -euo pipefail

: "${EXPERTFLOW_DIR:?set ExpertFlow checkout}"
: "${EXPERTFLOW_PY:?set isolated Python executable}"
: "${MIXTRAL_MODEL_PATH:?set local Mixtral snapshot}"
: "${EXPERTFLOW_DATASET_PATH:?set save_to_disk dataset}"
: "${EXPERTFLOW_PREDICTOR_PATH:?set matching RPP checkpoint}"
: "${EXPERTFLOW_OUTPUT_DIR:?set output directory}"
: "${MICRO_GREEDY_SCRIPT:?set benchmark_greedy.py path}"

mkdir -p "$EXPERTFLOW_OUTPUT_DIR"
cd "$EXPERTFLOW_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1

for mode in ${EXPERTFLOW_GREEDY_MODES:-no_prefetch online_predict}; do
  "$EXPERTFLOW_PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$MICRO_GREEDY_SCRIPT" \
    --model-path "$MIXTRAL_MODEL_PATH" \
    --dataset-path "$EXPERTFLOW_DATASET_PATH" \
    --predictor-path "$EXPERTFLOW_PREDICTOR_PATH" \
    --mode "$mode" \
    --batch-size "${EXPERTFLOW_BATCH_SIZE:-4}" \
    --num-batches "${EXPERTFLOW_NUM_BATCHES:-4}" \
    --new-tokens "${EXPERTFLOW_NEW_TOKENS:-16}" \
    --offload-size "${EXPERTFLOW_OFFLOAD_SIZE:-4}" \
    --prompt-selection "${EXPERTFLOW_PROMPT_SELECTION:-first}" \
    > "$EXPERTFLOW_OUTPUT_DIR/${mode}.log" 2>&1
done
