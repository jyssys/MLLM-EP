#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: campaign.sh primary|secondary|calibration|run ...}
shift
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_spec_elastic_runs"}
assets="$server/h200_composability_runs"
frozen="$server/h200_resource_pd_runs/frozen"
runner=poc_flashvep/pd_sd_composability_discovery/run.sh
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root"
export PDSD_WALL_SECONDS=${PDSD_WALL_SECONDS:-1150}

mkdir -p "$root"
if [[ ! -e "$root/model-assets" ]]; then ln -s "$assets/model-assets" "$root/model-assets"; fi

run() {
    local epoch=$1 family=$2 mode=$3 method=$4 width=$5 cap=$6 devices=$7
    shift 7
    local nominal=$cap gib blocks
    local -a options=()
    if [[ -f "$root/$epoch/state/complete.json" ]]; then return 0; fi
    if [[ -e "$root/$epoch/state/failure.json" || -e "$root/$epoch/result" ]]; then return 1; fi
    if [[ "$family" == dense ]]; then
        read -r gib blocks < <(awk -v method="$method" '$1 == method {print $2, $3}' "$assets/factorial_cache_gib.tsv")
    else
        gib=48
        blocks=0
    fi
    if [[ "$method" == dflash ]]; then
        # The V1 scheduler reserves (trained proposals - 1) slots per sequence.
        nominal=$((cap + 128 * (width - 1)))
        options+=(--draft-tokens "$width")
    elif [[ "$method" == eagle3 ]]; then
        options+=(--draft-tokens "$width")
    fi
    printf '%s START %s %s %s K=%s C=%s configured=%s GPUs=%s\n' "$(date -Is)" "$epoch" "$mode" "$method" "$width" "$cap" "$nominal" "$devices"
    if bash "$runner" "$epoch" "$devices" "$family" "$mode" "$method" \
        --batch-tokens "$nominal" --cache-gib "$gib" --target-blocks "$blocks" --max-seqs 128 \
        "${options[@]}" "$@" > "$root/$epoch.launch.log" 2>&1; then
        printf '%s DONE  %s\n' "$(date -Is)" "$epoch"
    else
        printf '%s FAIL  %s\n' "$(date -Is)" "$epoch" >&2
        return 1
    fi
}

paired() {
    local stage=$1 family=$2 method=$3 width=$4 first=$5
    shift 5
    local second=pd mode
    if [[ "$first" == pd ]]; then second=dp; fi
    for mode in "$first" "$second"; do
        local -a options=()
        if [[ "$mode" == dp ]]; then
            options+=(--mixed-chunk-cap 128)
            if [[ "$method" == dflash ]]; then options+=(--skip-unused-dflash-queries); fi
        elif [[ "$method" == dflash ]]; then
            options+=(--omit-p-dflash-query)
        fi
        run "$stage-$family-$mode-$method-k$width" "$family" "$mode" "$method" "$width" 8192 5,6 \
            "${options[@]}" "$@" || true
    done
}

long=$frozen/16384x128-n128.json
short=$frozen/4096x256-n128.json
primary=(--case "long:$long:1.85" --case "short:$short:5.912" \
    --case "long64:$frozen/16384x64-n128.json:1.85")
secondary=(--case "long256:$frozen/16384x256-n128.json:1.85" \
    --case "large:$frozen/32768x128-n128.json:0.925" --case "low:$long:0.925" \
    --case "higher:$long:2.314" --case "middle:$frozen/8192x128-n128.json:3.70" \
    --case "middle-low:$frozen/8192x128-n128.json:2.30")

case "$phase" in
primary)
    paired primary dense eagle3 3 dp "${primary[@]}"
    paired primary dense eagle3 1 pd "${primary[@]}"
    paired primary dense eagle3 5 dp "${primary[@]}"
    paired primary dense dflash 15 pd "${primary[@]}"
    paired primary dense ar 0 dp "${primary[@]}"
    for configuration in ar:0 eagle3:1 eagle3:3 eagle3:5 dflash:15; do
        IFS=: read -r method width <<< "$configuration"
        options=()
        if [[ "$method" == dflash ]]; then options=(--skip-unused-dflash-queries); fi
        run "short-fixed-dense-dp-$method-k$width" dense dp "$method" "$width" 256 5,6 \
            "${options[@]}" --case "short:$short:5.912" || true
    done
    ;;
secondary)
    paired secondary dense eagle3 1 dp --limit 64 "${secondary[@]}"
    paired secondary dense eagle3 3 pd --limit 64 "${secondary[@]}"
    paired secondary dense eagle3 5 dp --limit 64 "${secondary[@]}"
    paired secondary dense dflash 15 pd --limit 64 "${secondary[@]}"
    paired secondary dense ar 0 dp --limit 64 "${secondary[@]}"
    ;;
calibration)
    for configuration in ar:0 eagle3:1 eagle3:3 eagle3:5 dflash:15; do
        IFS=: read -r method width <<< "$configuration"
        run "capacity-dense-prefill-$method-k$width" dense prefill "$method" "$width" 8192 5 \
            --limit 40 --case "long:$long:10" --case "short:$short:30" \
            --case "middle:$frozen/8192x128-n128.json:18" || true
        run "capacity-dense-pd-$method-k$width" dense pd "$method" "$width" 8192 5,6 \
            --decode-burst 1 4 8 16 --limit 24 --case "long:$long:1.85" --case "short:$short:5.912" \
            --case "middle:$frozen/8192x128-n128.json:3.70" || true
    done
    ;;
run)
    run "$@"
    ;;
*)
    printf 'Unknown phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
