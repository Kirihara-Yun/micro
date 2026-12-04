#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${MICRO_V2_3DAY_OUT:-/home/qinzy/micro_v2_3day_20261202}"
PY="${MICRO_V2_PYTHON:-/home/qinzy/.conda/envs/kt/bin/python}"
DEADLINE="$(date -d '2026-12-04 20:30:00 +0800' +%s)"
STATUS="$OUT/frequency_gpu_probe_status.log"

note() { echo "$(date -Is) $*" | tee -a "$STATUS"; }
idle() { [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; }
wait_idle() {
    while ! idle; do
        if (( $(date +%s) >= DEADLINE )); then
            note "DEADLINE_GPU_BUSY"
            return 1
        fi
        sleep 60
    done
}

note "PROBE_WAIT"
for batch in 8 16; do
    for policy in lru frequency; do
        wait_idle
        if (( $(date +%s) >= DEADLINE )); then note "DEADLINE_REACHED"; exit 0; fi
        case_dir="$OUT/day2/cases/diverse_b${batch}_short_n32"
        target="$OUT/analysis_replay_b${batch}_${policy}.json"
        note "PROBE_BEGIN batch=$batch policy=$policy"
        "$PY" "$ROOT/replay_expert_cache.py" "$case_dir/routes.jsonl" \
            --capacity-gib 24 --repeat 2 --policy "$policy" --output "$target"
        note "PROBE_DONE batch=$batch policy=$policy"
    done
done
note "PROBE_COMPLETE"
