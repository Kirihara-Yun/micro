#!/usr/bin/env bash
set -euo pipefail

: "${EXPERTFLOW_DIR:?set ExpertFlow checkout}"
: "${EXPERTFLOW_PY:?set isolated Python executable}"
: "${MIXTRAL_MODEL_PATH:?set local Mixtral snapshot}"
: "${EXPERTFLOW_DATASET_PATH:?set save_to_disk dataset}"
: "${EXPERTFLOW_PREDICTOR_PATH:?set matching RPP checkpoint}"
: "${EXPERTFLOW_OUTPUT_DIR:?set output directory}"

mkdir -p "$EXPERTFLOW_OUTPUT_DIR"
cd "$EXPERTFLOW_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1

batch_size=${EXPERTFLOW_BATCH_SIZE:-4}
offload_size=${EXPERTFLOW_OFFLOAD_SIZE:-4}
new_tokens=${EXPERTFLOW_NEW_TOKENS:-16}
num_batches=${EXPERTFLOW_NUM_BATCHES:-4}

read -r -a modes <<< "${EXPERTFLOW_MODES:-baseline predict_offline}"
for mode in "${modes[@]}"; do
  extra=()
  case "$mode" in
    baseline) extra=(--is_baseline) ;;
    predict_no_prefetch) extra=(--disable_prefetch) ;;
    predict_offline) ;;
    predict_online) extra=(--is_predict) ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
  esac
  "$EXPERTFLOW_PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
    benchmark/benchmark_offload.py \
    --model_path "$MIXTRAL_MODEL_PATH" \
    --model_name mistralai/Mixtral-8x7B-Instruct-v0.1 \
    --dataset_path "$EXPERTFLOW_DATASET_PATH" \
    --predictor_path "$EXPERTFLOW_PREDICTOR_PATH" \
    --data_name wmt16 \
    --offload_size "$offload_size" \
    --batch_size "$batch_size" \
    --max_new_tokens "$new_tokens" \
    --num_batches "$num_batches" \
    --top_n 2 \
    "${extra[@]}" \
    > "$EXPERTFLOW_OUTPUT_DIR/${mode}_b${batch_size}_o${offload_size}.log" 2>&1
done
