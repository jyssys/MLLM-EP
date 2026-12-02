#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: campaign.sh pilot METHOD [INVENTORY...] | capacity METHOD PREFIX | run NAME DEVICES MODE METHOD WIDTH CAP OPTIONS}
shift
server=${FIXED_K_BOUNDARY_SERVER:-/home1/irteam/MLLM_PD}
root=${PDSD_RUN_ROOT:-"$server/h200_fixed_k_boundary_runs"}
driver=${FIXED_K_DRIVER_ROOT:-"$server/h200-fixed-k-boundary"}
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root"
export PDSD_WALL_SECONDS=${PDSD_WALL_SECONDS:-5200}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$root"
if [[ ! -e "$root/model-assets" ]]; then ln -s "$server/h200_composability_runs/model-assets" "$root/model-assets"; fi

run() {
    local name=$1 devices=$2 mode=$3 method=$4 width=$5 cap=$6
    shift 6
    local epoch="$name-dense-$mode-$method-k$width" nominal=$cap gib blocks calibrating_decode=false arg
    local -a options=()
    if [[ -f "$root/$epoch/state/complete.json" ]]; then return 0; fi
    if [[ -e "$root/$epoch" ]]; then printf '%s skipped existing epoch\n' "$epoch" >&2; return 1; fi
    read -r gib blocks < <(awk -v method="$method" '$1 == method {print $2, $3}' "$server/h200_composability_runs/factorial_cache_gib.tsv")
    for arg in "$@"; do
        if [[ "$arg" == --decode-burst ]]; then calibrating_decode=true; fi
    done
    if [[ "$method" == dflash ]]; then
        nominal=$((cap + 128 * (width - 1)))
        if [[ "$mode" == dp || "$mode" == hybrid ]]; then options+=(--skip-unused-dflash-queries); fi
        if [[ "$mode" != dp && "$calibrating_decode" == false ]]; then options+=(--omit-p-dflash-query); fi
    fi
    printf '%s START %s GPUs=%s C=%s nominal=%s\n' "$(date -Is)" "$epoch" "$devices" "$cap" "$nominal"
    if (cd "$driver" && bash poc_flashvep/pd_sd_composability_discovery/run.sh "$epoch" "$devices" dense "$mode" "$method" \
        --batch-tokens "$nominal" --max-model-len 40960 --cache-gib "$gib" --target-blocks "$blocks" --max-seqs 128 \
        --draft-tokens "$width" "${options[@]}" "$@") > "$root/$epoch.launch.log" 2>&1; then
        printf '%s DONE %s\n' "$(date -Is)" "$epoch"
    else
        printf '%s FAIL %s\n' "$(date -Is)" "$epoch" >&2
        return 1
    fi
}

case "$phase" in
pilot)
    method=${1:-dflash}
    if (( $# )); then shift; fi
    inventories=("$@")
    series=pilot
    if (( ${#inventories[@]} == 0 )); then
        inventories=(longbench-pools.json extra-pools.json)
    else
        series=additional-pilot
    fi
    width=15
    if [[ "$method" == eagle3 ]]; then width=3; fi
    while IFS=$'\t' read -r name path qps; do
        cases+=(--case "$name:$root/$path:$qps" --natural-case "$name")
    done < <(python - "$root" "${inventories[@]}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for inventory in sys.argv[2:]:
    data = json.loads((root / 'workloads' / inventory).read_text())
    for item in data['profile_cases']:
        print(item['name'], item['path'], item['qps'], sep='\t')
PY
    )
    run "${FIXED_K_PILOT_SERIES:-$series}" 5,6 dp "$method" "$width" 8192 --mixed-chunk-cap 128 --temporal-counters --warm 2 "${cases[@]}"
    ;;
capacity)
    method=${1:?Decoder for capacity calibration}
    trace=${2:?Absolute matched control trace prefix}
    series=${FIXED_K_CAPACITY_SERIES:-stages}
    width=15
    if [[ "$method" == eagle3 ]]; then width=3; fi
    run "$series" 5 prefill "$method" "$width" 8192 --limit 64 \
        --case "low:$trace-low.json:20" --case "high:$trace-high.json:20" --case "mixed:$trace-mixed.json:20"
    run "$series" 5,6 pd "$method" "$width" 8192 --decode-burst 1 4 8 16 24 --limit 64 \
        --case "low:$trace-low.json:1" --case "high:$trace-high.json:1" --case "mixed:$trace-mixed.json:1"
    ;;
run)
    run "$@"
    ;;
*)
    printf 'Unknown phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
