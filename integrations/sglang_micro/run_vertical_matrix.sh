#!/usr/bin/env bash
# Run the prepared capacity sweep after training has released the A100.
set -euo pipefail
: "${MICRO_VERTICAL_SERVING_ROOT:?Directory containing exported models and layouts}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$MICRO_VERTICAL_SERVING_ROOT"
export MICRO_CONTROL_MODEL="${MICRO_CONTROL_MODEL:-$ROOT/control_model}"
export MICRO_CARRY_MODEL="${MICRO_CARRY_MODEL:-$ROOT/carry_model}"

for slots in ${MICRO_VERTICAL_SLOT_SWEEP:-512 768 1704}; do
    export MICRO_CONTROL_LAYOUT="$ROOT/control_${slots}.npz"
    export MICRO_CARRY_LAYOUT="$ROOT/carry_${slots}.npz"
    export MICRO_BENCH_OUTPUT="$ROOT/serve_${slots}"
    if [[ -f "$MICRO_BENCH_OUTPUT/done" ]]; then
        continue
    fi
    while true; do
        status=0
        bash "$HERE/run_vertical_serving.sh" || status=$?
        if (( status == 0 )); then break; fi
        if (( status != 75 )); then exit "$status"; fi
        sleep 30
    done
done
