#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: campaign.sh pilot|reference|run ...}
shift
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
assets="$server/h200_composability_runs"
frozen="$server/h200_resource_pd_runs/frozen"
runner=poc_flashvep/pd_sd_composability_discovery/run.sh
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root"

mkdir -p "$root"
if [[ ! -e "$root/model-assets" ]]; then ln -s "$assets/model-assets" "$root/model-assets"; fi

launch() {
    local epoch=$1 family=$2 topology=$3 method=$4 budget=$5 devices=$6
    shift 6
    if [[ -e "$root/$epoch/state/complete.json" ]]; then return 0; fi
    if [[ -e "$root/$epoch/state/failure.json" ]]; then return 1; fi

    local nominal=$budget gib blocks
    local -a decoding=()
    if [[ "$method" == dflash ]]; then
        # Parallel draft work reserves (proposals - 1) slots for every
        # configured sequence, which are unavailable to the target scheduler.
        if [[ "$family" == dense ]]; then
            nominal=$((budget + 128 * 14))
        else
            nominal=$((budget + 128 * 6))
        fi
    elif [[ "$method" == eagle3 ]]; then
        if [[ "$family" == dense ]]; then decoding=(--draft-tokens 3)
        else decoding=(--draft-tokens 1); fi
    fi
    if [[ "$family" == dense ]]; then
        read -r gib blocks < <(awk -v decoder="$method" '$1 == decoder {print $2, $3}' "$assets/factorial_cache_gib.tsv")
    else
        gib=48
        blocks=0
    fi
    printf '%s START %s target=%s configured=%s\n' "$(date -Is)" "$epoch" "$budget" "$nominal"
    if bash "$runner" "$epoch" "$devices" "$family" "$topology" "$method" \
        --batch-tokens "$nominal" --max-seqs 128 --cache-gib "$gib" --target-blocks "$blocks" \
        "${decoding[@]}" "$@" > "$root/$epoch.launch.log" 2>&1; then
        printf '%s DONE  %s\n' "$(date -Is)" "$epoch"
    else
        printf '%s FAIL  %s\n' "$(date -Is)" "$epoch" >&2
        return 1
    fi
}

primary=(
    --case "long:$frozen/16384x128-n128.json:1.85"
    --case "short:$frozen/4096x256-n128.json:5.912"
)
if [[ "$phase" == pilot ]]; then
    for budget in 1024 8192 512 2048 4096 256 128; do
        methods=(ar eagle3 dflash)
        if (( budget == 8192 || budget == 2048 )); then methods=(dflash ar eagle3); fi
        if (( budget == 512 || budget == 256 )); then methods=(eagle3 dflash ar); fi
        for method in "${methods[@]}"; do
            launch "pilot-dense-dp-$method-c$budget" dense dp "$method" "$budget" 5,6 \
                --limit 64 "${primary[@]}" || true
        done
    done
elif [[ "$phase" == reference ]]; then
    round=${1:?Reference needs a repeat index}
    shift
    methods=(ar eagle3 dflash)
    if [[ "$round" == 2 ]]; then methods=(eagle3 dflash ar); fi
    if [[ "$round" == 3 ]]; then methods=(dflash ar eagle3); fi
    for method in "${methods[@]}"; do
        control=()
        if [[ "$method" == dflash ]]; then control=(--independent-d-batch-tokens 8192); fi
        launch "reference-dense-pd-$method-r$round" dense pd "$method" 8192 5,6 \
            "${control[@]}" "${primary[@]}" "$@" || true
    done
elif [[ "$phase" == run ]]; then
    launch "$@"
else
    printf 'Unknown campaign phase %s\n' "$phase" >&2
    exit 2
fi
