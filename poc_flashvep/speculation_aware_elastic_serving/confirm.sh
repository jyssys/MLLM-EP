#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: confirm.sh geometry|scopes|scale|hybrid|tuned-pd|middle-confirm|domains|middle-pressure|pressure-repeats|middle-yield|restart-probe|n512|heldout|moe|logits|repeat}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_spec_elastic_runs"}
frozen="$server/h200_resource_pd_runs/frozen"
assets="$server/h200_composability_runs/workloads"
study=poc_flashvep/speculation_aware_elastic_serving
export PDSD_RUN_ROOT="$root" PDSD_SERVER_ROOT="$server"

launch() { bash "$study/campaign.sh" run "$@" || true; }

topology() {
    local epoch=$1 family=$2 mode=$3 method=$4 width=$5 gpus=$6
    shift 6
    local -a options=()
    if [[ "$mode" == dp ]]; then
        options+=(--mixed-chunk-cap 128)
        if [[ "$method" == dflash ]]; then options+=(--skip-unused-dflash-queries); fi
    elif [[ "$method" == dflash ]]; then
        options+=(--omit-p-dflash-query)
    fi
    launch "$epoch-$family-$mode-$method-k$width" "$family" "$mode" "$method" "$width" 8192 "$gpus" \
        "${options[@]}" "$@"
}

long="$frozen/16384x128-n128.json"
short="$frozen/4096x256-n128.json"
case "$phase" in
geometry)
    for mode in dp pd; do
        topology budget-match dense "$mode" dflash 15 5,6 --case "long:$long:1.85" \
            --case "short:$short:5.912" --case "long64:$frozen/16384x64-n128.json:1.85"
    done
    for configuration in eagle3:1 eagle3:3 dflash:15 eagle3:5 ar:0; do
        IFS=: read -r method width <<< "$configuration"
        topology geometry dense dp "$method" "$width" 5,6 --geometry-counters --limit 64 \
            --case "long:$long:1.85"
    done
    for configuration in eagle3:1 eagle3:3 dflash:15 eagle3:5; do
        IFS=: read -r method width <<< "$configuration"
        topology geometry dense pd "$method" "$width" 5,6 --geometry-counters \
            --case "long:$long:1.85"
    done
    ;;
scopes)
    bash "$study/fixed_k.sh" datasets || true
    bash "$study/fixed_k.sh" long || true
    bash "$study/fixed_k.sh" scale eagle3 || true
    bash "$study/fixed_k.sh" scale dflash || true
    launch capacity-context-dense-prefill-dflash-k15 dense prefill dflash 15 8192 5 \
        --omit-p-dflash-query --limit 40 --case "long:$long:10" --case "short:$short:30" \
        --case "middle:$frozen/8192x128-n128.json:18"
    ;;

scale)
    for configuration in eagle3:1 eagle3:3 dflash:15 eagle3:5 ar:0; do
        IFS=: read -r method width <<< "$configuration"
        cases=(--case "long4:$long:3.70" --case "short4:$short:11.824" \
            --case "mixed4:$frozen/mixed-n128.json:5.912")
        topology scale dense dp "$method" "$width" 4,5,6,7 --replicas 4 "${cases[@]}"
        for prefill in 2 3 1; do
            topology "scale-p${prefill}d$((4-prefill))" dense pd "$method" "$width" 4,5,6,7 \
                --prefill-workers "$prefill" --decode-workers "$((4-prefill))" "${cases[@]}"
        done
    done
    ;;
hybrid)
    bash "$study/confirm.sh" pressure-repeats
    bash "$study/confirm.sh" middle-yield
    for configuration in eagle3:3 dflash:15; do
        IFS=: read -r method width <<< "$configuration"
        options=(--mixed-chunk-cap 128)
        if [[ "$method" == dflash ]]; then
            options+=(--skip-unused-dflash-queries --omit-p-dflash-query)
        fi
        for share in 25 50 75; do
            launch "hybrid-dense-hybrid-$method-k$width-pd$share" dense hybrid "$method" "$width" \
                8192 4,5,6,7 "${options[@]}" --hybrid-pd-pct "$share" --case "long4:$long:3.70" \
                --case "short4:$short:11.824" --case "mixed4:$frozen/mixed-n128.json:5.912"
        done
    done
    ;;
tuned-pd)
    for width in 3 5; do
        launch "primary-tuned-dense-pd-eagle3-k$width" dense pd eagle3 "$width" 8192 5,6 --prefill-budget 1 \
            --case "long:$long:1.85" --case "short:$short:5.912" \
            --case "long64:$frozen/16384x64-n128.json:1.85"
    done
    bash "$study/confirm.sh" middle-confirm
    ;;
middle-confirm)
    middle="$frozen/8192x128-n128.json"
    mkdir -p "$root/workloads"
    held="$root/workloads/middle-remaining64.json"
    python - "$middle" "$held" <<'PY'
from pathlib import Path
import json
import sys

source, out = map(Path, sys.argv[1:])
data = json.loads(source.read_text())
prompts = data['requests'][64:]
offset = prompts[0]['arrival_unit_s'] - 0.1
for record in prompts:
    record['arrival_unit_s'] -= offset
data.update(requests=prompts, regime='8192x128 remaining 64 source IDs', unique_token_sequences=len(prompts))
out.write_text(json.dumps(data, separators=(',', ':')) + '\n')
PY
    for repeat in 1 2; do
        modes=(dp pd)
        if (( repeat == 2 )); then modes=(pd dp); fi
        for width in 1 3; do
            for mode in "${modes[@]}"; do
                topology "mid-r$repeat" dense "$mode" eagle3 "$width" 5,6 \
                    --case "middle:$middle:3.70" --case "middle-heldout:$held:3.70"
            done
        done
    done
    launch mid-r1-tuned-dense-pd-eagle3-k3 dense pd eagle3 3 8192 5,6 --prefill-budget 1 \
        --case "middle:$middle:3.70" --case "middle-heldout:$held:3.70"
    for width in 1 3; do
        launch "mid-fixed-dense-dp-eagle3-k$width" dense dp eagle3 "$width" 512 5,6 \
            --case "middle:$middle:3.70" --case "middle-heldout:$held:3.70"
    done
    ;;
restart-probe)
    launch resident-dense-dp-eagle3-k3 dense dp eagle3 3 8192 5,6 --mixed-chunk-cap 128 \
        --transition-count 6 --resident-transition --limit 4 --case "long:$long:1.85"
    launch restart-dense-dp-eagle3-k3 dense dp eagle3 3 8192 5,6 --mixed-chunk-cap 128 \
        --transition-count 6 --limit 4 --case "long:$long:1.85"
    ;;
domains)
    for configuration in eagle3:3 dflash:15; do
        IFS=: read -r method width <<< "$configuration"
        for mode in dp pd; do
            topology domains dense "$mode" "$method" "$width" 5,6 \
                --case "fast:$root/workloads/$method-fast.json:1.85" \
                --case "slow:$root/workloads/$method-slow.json:1.85" \
                --case "slow-low:$root/workloads/$method-slow.json:0.925" \
                --case "fast-low:$root/workloads/$method-fast.json:0.925"
        done
        launch "domains-dense-prefill-$method-k$width" dense prefill "$method" "$width" 8192 5 \
            --case "fast:$root/workloads/$method-fast.json:10" \
            --case "slow:$root/workloads/$method-slow.json:10"
    done
    bash "$study/confirm.sh" middle-pressure
    ;;
middle-pressure)
    middle="$frozen/8192x128-n128.json"
    for configuration in 1:pd,dp 3:dp,pd; do
        IFS=: read -r width order <<< "$configuration"
        IFS=, read -r -a modes <<< "$order"
        for mode in "${modes[@]}"; do
            topology mid-pressure dense "$mode" eagle3 "$width" 5,6 \
                --case "middle-near:$middle:4.10" --case "middle-edge:$middle:4.30"
        done
    done
    ;;
pressure-repeats)
    middle="$frozen/8192x128-n128.json"
    next_trace="$root/workloads/middle-confirm-seed-20261204.json"
    python - "$middle" "$next_trace" <<'WORKLOAD'
from pathlib import Path
import json
from random import Random
import sys

source, out = map(Path, sys.argv[1:])
data = json.loads(source.read_text())
rng = Random(20261204)
arrival = 0.0
for row in data["requests"]:
    arrival += rng.expovariate(1.0)
    row["arrival_unit_s"] = arrival
data["regime"] = "8192x128 independent Poisson seed 20261204"
out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
WORKLOAD
    cases=(--case "middle-near:$middle:4.10" --case "middle-edge-new:$next_trace:4.30")
    for configuration in 3:pd,dp 1:dp,pd; do
        IFS=: read -r width order <<< "$configuration"
        IFS=, read -r -a modes <<< "$order"
        for mode in "${modes[@]}"; do
            topology pressure-r2 dense "$mode" eagle3 "$width" 5,6 "${cases[@]}"
        done
        for cap in 256 512; do
            launch "pressure-fixedc$cap-dense-dp-eagle3-k$width" dense dp eagle3 "$width" "$cap" 5,6 "${cases[@]}"
        done
    done
    launch pressure-r2-tuned-dense-pd-eagle3-k3 dense pd eagle3 3 8192 5,6 --prefill-budget 1 "${cases[@]}"
    ;;
middle-yield)
    middle="$frozen/8192x128-n128.json"
    groups="$root/workloads/middle-yield"
    topology mid-yield-cal dense pd eagle3 3 5,6 --geometry-counters --case "middle:$middle:3.70"
    receipt="$root/mid-yield-cal-dense-pd-eagle3-k3/result/middle-observer.json"
    if [[ -f "$receipt" ]] && python -m poc_flashvep.speculation_aware_elastic_serving.freeze_domains \
            --source "$middle" --method eagle3 --receipt "$receipt" --out "$groups"; then
        cases=(--case "fast:$groups/eagle3-fast.json:4.30" --case "slow:$groups/eagle3-slow.json:4.30"
               --case "slow-low:$groups/eagle3-slow.json:3.70" --case "fast-low:$groups/eagle3-fast.json:3.70")
        for mode in pd dp; do
            topology middle-yield dense "$mode" eagle3 3 5,6 "${cases[@]}"
        done
        launch middle-yield-dense-prefill-eagle3-k3 dense prefill eagle3 3 8192 5 \
            --case "fast:$groups/eagle3-fast.json:18" --case "slow:$groups/eagle3-slow.json:18"
    fi
    ;;
n512)
    shift
    width=${1:?N512 requires a registered EAGLE3 width}
    repeat=${2:?N512 requires a repeat ID}
    trace="$server/h200_chunked_sd_runs/workloads/long-n512.json"
    for mode in dp pd; do
        topology "persistence-r$repeat" dense "$mode" eagle3 "$width" 5,6 --limit 512 \
            --case "long512:$trace:1.85"
    done
    ;;
heldout)
    bash "$study/fixed_k.sh" scale-c256
    case_list=(--natural-case longbench --natural-case summarization --natural-case reasoning --natural-case code
        --natural-case sharegpt
        --case "longbench:$assets/longbench-natural-n64.json:1.10"
        --case "summarization:$assets/govreport-natural-n32.json:1.10"
        --case "reasoning:$assets/gsm8k-natural-n64.json:4.00" --case "code:$assets/humaneval-natural-n32.json:4.00"
        --case "sharegpt:$server/h200_chunked_sd_runs/workloads/sharegpt-natural.json:4.00")
    for mode in pd dp; do
        topology heldout dense "$mode" eagle3 3 5,6 "${case_list[@]}"
        topology heldout dense "$mode" dflash 15 5,6 "${case_list[@]}"
        topology heldout dense "$mode" ar 0 5,6 "${case_list[@]}"
    done
    ;;
moe)
    for configuration in ar:0 eagle3:1 dflash:7; do
        IFS=: read -r method width <<< "$configuration"
        for mode in dp pd; do
            topology generality moe "$mode" "$method" "$width" 5,6 --limit 64 \
                --case "long:$long:1.85" --case "long-low:$long:1.30" \
                --case "short:$short:5.912" --case "short-low:$short:3.00"
        done
    done
    ;;
repeat)
    shift
    repeat=${1:?Repeat requires an independent restart ID}
    shift
    configurations=("$@")
    if (( ${#configurations[@]} == 0 )); then configurations=(ar:0 eagle3:1 eagle3:3); fi
    for configuration in "${configurations[@]}"; do
        IFS=: read -r method width <<< "$configuration"
        for mode in pd dp; do
            topology "repeat-$repeat" dense "$mode" "$method" "$width" 5,6 --case "long:$long:1.85"
        done
    done
    ;;
logits)
    mkdir -p "$root/workloads"
    for configuration in eagle3:3 dflash:15; do
        IFS=: read -r method width <<< "$configuration"
        series=primary
        if [[ "$method" == dflash ]]; then series=budget-match; fi
        replay="$root/workloads/divergence-$method.json"
        if [[ ! -f "$replay" ]]; then
            python -m poc_flashvep.chunked_prefill_sd_coexecution.divergence \
                --reference "$root/$series-dense-pd-$method-k$width/result/long/requests.jsonl" \
                --trial "$root/$series-dense-dp-$method-k$width/result/long/requests.jsonl" \
                --source "$long" --width "$((width+1))" --out "$replay"
        fi
        bash poc_flashvep/chunked_prefill_sd_coexecution/run_physical.sh "logits-$method-k$width" dense "$method" \
            --contexts 16384 --prefill 256 --batches 1 4 --repeats 2 --divergence "$replay" || true
    done
    ;;
*)
    printf 'Unknown confirmation phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
