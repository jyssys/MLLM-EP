#!/usr/bin/env bash
set -euo pipefail

deadline=${1:?Usage: extension.sh latest-finish-unix-seconds}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
study=poc_flashvep/chunked_prefill_sd_coexecution
snapshot=$(mktemp -d /tmp/chunked-sd-phases.XXXXXX)
trap 'rm -rf "$snapshot"' EXIT

run() {
    local script=$1 stage=$2 status=0
    cp "$study/$script.sh" "$snapshot/$script.sh"
    printf '%s START %s %s\n' "$(date -Is)" "$script" "$stage"
    bash "$snapshot/$script.sh" "$stage" || status=$?
    printf '%s EXIT  %s %s %s\n' "$(date -Is)" "$script" "$stage" "$status"
}

optional() {
    local minutes=$1
    shift
    if (( $(date +%s) + minutes * 60 <= deadline )); then
        run "$@"
    else
        printf '%s NOT_RUN %s %s. Remaining time below %s minutes.\n' "$(date -Is)" "$1" "$2" "$minutes"
    fi
}

run persistence controls
if [[ -f "$root/v2-dense-dp-ar-c512-fixed-smoke/state/complete.json" ]]; then
    run latest observe
    run latest evaluate
    run latest joint
fi
for stage in phase-aware short long logits; do
    run persistence "$stage"
done
run confirm scale
run confirm natural
run persistence natural
run confirm residual
optional 27 confirm moe
optional 6 confirm moe-physical
optional 11 persistence short-capacity
optional 14 confirm transfer
optional 8 confirm ablation
optional 8 confirm apc
