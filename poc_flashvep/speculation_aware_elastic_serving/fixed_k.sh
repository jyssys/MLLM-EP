#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: fixed_k.sh long|datasets|scale|scale-c256|reverse-dflash}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_spec_elastic_runs"}
study=poc_flashvep/speculation_aware_elastic_serving
data="$root/workloads/fixed-k"
parent="$server/h200_composability_runs/workloads"
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root" PDSD_WALL_SECONDS=2100

launch() {
    local series=$1 mode=$2 method=$3 width=$4 gpu=$5
    shift 5
    local -a opts=()
    if [[ "$mode" == dp || "$mode" == hybrid ]]; then
        opts+=(--mixed-chunk-cap 128)
        if [[ "$method" == dflash ]]; then opts+=(--skip-unused-dflash-queries); fi
    fi
    if [[ "$method" == dflash && "$mode" != dp ]]; then opts+=(--omit-p-dflash-query); fi
    bash "$study/campaign.sh" run "$series-dense-$mode-$method-k$width" dense "$mode" "$method" "$width" \
        8192 "$gpu" "${opts[@]}" "$@" || true
}

if [[ "$phase" == long ]]; then
    "$server/mllm_epd_runtime_env/bin/python" -m poc_flashvep.speculation_aware_elastic_serving.fixed_workloads \
        --server "$server" --root "$root"
    for config in eagle3:3:4.30 dflash:15:1.85; do
        IFS=: read -r method width offered <<< "$config"
        for mode in dp pd; do
            launch fixed-long "$mode" "$method" "$width" 5,6 --limit 1600 --temporal-counters \
                --case "natural:$data/sharegpt-ordered.json:4.0" --natural-case natural \
                --case "controlled:$data/$method-controlled.json:$offered"
        done
    done
    bash "$study/campaign.sh" run fixed-long-c256-dense-dp-eagle3-k3 dense dp eagle3 3 256 5,6 \
        --limit 1600 --case "natural:$data/sharegpt-ordered.json:4.0" --natural-case natural \
        --case "controlled:$data/eagle3-controlled.json:4.30" || true
elif [[ "$phase" == datasets ]]; then
    for config in eagle3:3 dflash:15; do
        IFS=: read -r method width <<< "$config"
        launch fixed-data dp "$method" "$width" 5,6 --temporal-counters \
            --case "sharegpt:$server/h200_chunked_sd_runs/workloads/sharegpt-natural.json:4.0" --natural-case sharegpt \
            --case "longbench:$parent/longbench-natural-n64.json:1.10" --natural-case longbench \
            --case "govreport:$parent/govreport-natural-n32.json:1.10" --natural-case govreport \
            --case "gsm8k:$parent/gsm8k-natural-n64.json:4.0" --natural-case gsm8k \
            --case "humaneval:$parent/humaneval-natural-n32.json:4.0" --natural-case humaneval
    done
    bash "$study/campaign.sh" run resident-dense-dp-dflash-k15 dense dp dflash 15 8192 5,6 \
        --mixed-chunk-cap 128 --transition-count 6 --resident-transition --limit 4 \
        --case "long:$server/h200_resource_pd_runs/frozen/16384x128-n128.json:1.85" || true
elif [[ "$phase" == scale ]]; then
    method=${2:-eagle3}
    width=3
    offer=8.60
    if [[ "$method" == eagle3 ]]; then
        launch fixed-check pd dflash 15 5,6 --limit 1600 \
            --case "natural:$data/sharegpt-ordered.json:4.0" --natural-case natural
    fi
    if [[ "$method" == dflash ]]; then width=15; offer=3.70; fi
    cases=(--case "controlled:$data/$method-controlled.json:$offer" \
           --case "natural:$data/sharegpt-ordered.json:8.0" --natural-case natural --limit 1600)
    launch fixed-scale dp "$method" "$width" 4,5,6,7 --replicas 4 "${cases[@]}"
    launch fixed-scale-p2d2 pd "$method" "$width" 4,5,6,7 --prefill-workers 2 --decode-workers 2 "${cases[@]}"
    launch fixed-scale-p3d1 pd "$method" "$width" 4,5,6,7 --prefill-workers 3 --decode-workers 1 "${cases[@]}"
    launch fixed-scale hybrid "$method" "$width" 4,5,6,7 --hybrid-pd-pct 50 "${cases[@]}"
elif [[ "$phase" == scale-c256 ]]; then
    bash "$study/campaign.sh" run fixed-scale-c256-dense-dp-eagle3-k3 dense dp eagle3 3 256 4,5,6,7 \
        --replicas 4 --limit 1600 --case "controlled:$data/eagle3-controlled.json:8.60" \
        --case "natural:$data/sharegpt-ordered.json:8.0" --natural-case natural || true
elif [[ "$phase" == reverse-dflash ]]; then
    "$server/mllm_epd_runtime_env/bin/python" -m poc_flashvep.speculation_aware_elastic_serving.fixed_workloads \
        --server "$server" --root "$root" --reverse-dflash
    replay="controlled-reverse:$data/dflash-controlled-reverse.json:3.70"
    launch fixed-counterbalanced-p3d1 pd dflash 15 4,5,6,7 --prefill-workers 3 --decode-workers 1 \
        --limit 1600 --case "$replay"
    launch fixed-counterbalanced dp dflash 15 4,5,6,7 --replicas 4 --limit 1600 --case "$replay"
else
    exit 2
fi
