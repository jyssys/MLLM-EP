#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: confirm.sh phase}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
prior="$server/h200_composability_runs"
fixed="$server/h200_resource_pd_runs/frozen"
repo=poc_flashvep/chunked_prefill_sd_coexecution
runner="$repo/campaign.sh"
python="${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}/bin/python"
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root" PDSD_ASSET_ROOT="$prior"

run() {
    bash "$runner" run "$@" || true
}

main_cases=(
  --case "long:$fixed/16384x128-n128.json:1.85"
  --case "short:$fixed/4096x256-n128.json:5.912"
)
best() {
    "$python" -m poc_flashvep.chunked_prefill_sd_coexecution.analyze --root "$root" --select
}

case "$phase" in
physical-smoke)
    bash "$repo/run_physical.sh" physical-dense-eagle3-smoke dense eagle3 \
        --contexts 4096 --batches 1 4 --prefill 256 1024 --repeats 4
    ;;
reference)
    bash "$runner" reference 1
    run reference-dense-pd-dflash-contextonly dense pd dflash 8192 5,6 \
        --independent-d-batch-tokens 8192 --omit-p-dflash-query "${main_cases[@]}"
    ;;
matched)
    while read -r method workload cap; do
        if [[ "$workload" == long ]]; then
            case_args=(--case "long:$fixed/16384x128-n128.json:1.85")
        else
            case_args=(--case "short:$fixed/4096x256-n128.json:5.912")
        fi
        run "matched-dense-dp-$method-c$cap-$workload" dense dp "$method" "$cap" 5,6 "${case_args[@]}"
    done < <(best)
    ;;
latest-smoke)
    bash "$repo/latest.sh" smoke
    ;;
ladder)
    while read -r method metric cap; do
        if [[ "$metric" == long ]]; then
            length=16384x128
            rates=(0.925 1.388 1.85 2.314 2.60)
        else
            length=4096x256
            rates=(2.956 4.434 5.912 7.390 8.868)
        fi
        cases=()
        for rate in "${rates[@]}"; do
            cases+=(--case "$metric-$rate:$fixed/$length-n128.json:$rate")
        done
        run "ladder-dense-dp-$method-c$cap-$metric" dense dp "$method" "$cap" 5,6 "${cases[@]}"
    done < <(best)
    for method in ar eagle3 dflash; do
        options=()
        if [[ "$method" == dflash ]]; then options=(--independent-d-batch-tokens 8192); fi
        run "ladder-dense-pd-$method-c8192" dense pd "$method" 8192 5,6 "${options[@]}" \
            --case "long-0.925:$fixed/16384x128-n128.json:0.925" \
            --case "long-1.388:$fixed/16384x128-n128.json:1.388" \
            --case "long-2.314:$fixed/16384x128-n128.json:2.314" \
            --case "long-2.60:$fixed/16384x128-n128.json:2.60" \
            --case "short-2.956:$fixed/4096x256-n128.json:2.956" \
            --case "short-4.434:$fixed/4096x256-n128.json:4.434" \
            --case "short-7.390:$fixed/4096x256-n128.json:7.390" \
            --case "short-8.868:$fixed/4096x256-n128.json:8.868"
    done
    ;;
trace)
    for method in ar eagle3 dflash; do
        for cap in 512 8192; do
            run "observer-dense-dp-$method-c$cap" dense dp "$method" "$cap" 5,6 \
                --limit 40 --observe --poll-gpu "${main_cases[@]}"
        done
    done
    for method in eagle3 dflash; do
        run "observer-dense-dp-$method-c256" dense dp "$method" 256 5,6 \
            --limit 40 --observe --poll-gpu "${main_cases[@]}"
    done
    ;;
physical)
    for method in ar eagle3 dflash; do
        bash "$repo/run_physical.sh" "physical-dense-$method" dense "$method" \
            --repeats 8 --gpm >> "$root/physical.log" 2>&1 || true
        bash "$repo/run_physical.sh" "physical-dense-$method-operators" dense "$method" \
            --eager-operators --contexts 4096 16384 --prefill 256 1024 4096 \
            --batches 1 8 --repeats 5 >> "$root/physical.log" 2>&1 || true
    done
    ;;
skip-control)
    for cap in 128 256; do
        run "skip-dense-dp-dflash-c$cap-native" dense dp dflash "$cap" 5,6 --limit 64 "${main_cases[@]}"
        run "skip-dense-dp-dflash-c$cap-contextonly" dense dp dflash "$cap" 5,6 \
            --skip-unused-dflash-queries --limit 64 "${main_cases[@]}"
    done
    ;;
controls)
    bash "$repo/confirm.sh" skip-control
    for method in ar eagle3 dflash; do
        for cap in 128 256 512 1024; do
            run "adaptive-dense-dp-$method-c8192-mixed$cap" dense dp "$method" 8192 5,6 \
                --mixed-chunk-cap "$cap" --limit 64 "${main_cases[@]}"
        done
    done
    for cap in 512 8192; do
        run "adaptive-dense-dp-eagle3-c$cap-width" dense dp eagle3 "$cap" 5,6 \
            --adaptive-width "${main_cases[@]}"
    done
    run adaptive-dense-dp-eagle3-c8192-combined dense dp eagle3 8192 5,6 \
        --adaptive-width --mixed-chunk-cap 512 "${main_cases[@]}"
    ;;
scale)
    for method in ar eagle3 dflash; do
        cap=$(best | awk -v key="$method" '$1 == key && $2 == "long" {print $3}')
        if [[ -z "$cap" ]]; then cap=512; fi
        for count in 2 4; do
            gpus=5,6
            rates=(1.85 3.0)
            if (( count == 4 )); then gpus=4,5,6,7; rates=(3.70 6.0); fi
            scale_cases=(--case "mixed:$fixed/mixed-n128.json:${rates[1]}")
            if (( count == 4 )); then scale_cases+=(--case "l16:$fixed/16384x128-n128.json:${rates[0]}"); fi
            run "scale-dense-dp-$method-c$cap-dp$count" dense dp "$method" "$cap" "$gpus" \
                --replicas "$count" "${scale_cases[@]}"
            run "scale-observe-dense-dp-$method-c$cap-dp$count" dense dp "$method" "$cap" "$gpus" \
                --replicas "$count" --limit 64 --observe --poll-gpu \
                --case "mixed:$fixed/mixed-n128.json:${rates[1]}"
            if (( count == 4 )); then
                for routing in round-robin least-tokens; do
                    run "scale-dense-dp-$method-c$cap-dp$count-$routing" dense dp "$method" "$cap" "$gpus" \
                        --replicas "$count" --replica-routing "$routing" \
                        --case "mixed:$fixed/mixed-n128.json:${rates[1]}"
                done
                if [[ -f "$root/phase-aware-selected.tsv" ]]; then
                    mixed_cap=$(awk -v decoder="$method" '$1 == decoder && $2 == "long" {print $3}' "$root/phase-aware-selected.tsv")
                    if [[ -n "$mixed_cap" ]]; then
                        run "scale-dense-dp-$method-c8192-dp4-mixed$mixed_cap" dense dp "$method" 8192 "$gpus" \
                            --replicas 4 --mixed-chunk-cap "$mixed_cap" \
                            --case "mixed:$fixed/mixed-n128.json:${rates[1]}"
                    fi
                fi
            fi
        done
    done
    for method in ar eagle3 dflash; do
        options=()
        if [[ "$method" == dflash ]]; then options=(--independent-d-batch-tokens 8192 --omit-p-dflash-query); fi
        for n_prefill in 2 3; do
            n_decode=$((4 - n_prefill))
            run "scale-dense-pd-$method-c8192-p${n_prefill}d${n_decode}" dense pd "$method" 8192 4,5,6,7 \
                --prefill-workers "$n_prefill" --decode-workers "$n_decode" "${options[@]}" \
                --case "l16:$fixed/16384x128-n128.json:3.70"
        done
    done
    ;;
moe)
    for method in ar eagle3 dflash; do
        for cap in 512 8192; do
            run "cross-moe-dp-$method-c$cap" moe dp "$method" "$cap" 5,6 "${main_cases[@]}"
        done
        run "cross-moe-pd-$method-c8192" moe pd "$method" 8192 5,6 "${main_cases[@]}"
    done
    ;;
scale-phase-long)
    for method in eagle3 dflash; do
        mixed_cap=$(awk -v decoder="$method" '$1 == decoder && $2 == "long" {print $3}' "$root/phase-aware-selected.tsv")
        if [[ -n "$mixed_cap" ]]; then
            run "scale-dense-dp-$method-c8192-dp4-mixed$mixed_cap-l16" dense dp "$method" 8192 4,5,6,7 \
                --replicas 4 --mixed-chunk-cap "$mixed_cap" \
                --case "l16:$fixed/16384x128-n128.json:3.70"
        fi
    done
    ;;
moe-physical)
    # Cover a matched online decoder comparison when the deadline excludes the
    # full secondary-model grid.
    for method in ar eagle3 dflash; do
        if [[ ! -f "$root/cross-moe-dp-$method-c512/state/complete.json" &&
              ! -f "$root/cross-moe-dp-$method-c512/state/failure.json" ]]; then
            run "cross-moe-dp-$method-c512-screen" moe dp "$method" 512 5,6 --limit 64 "${main_cases[@]}"
        fi
    done
    for method in ar eagle3; do
        bash "$repo/run_physical.sh" "physical-moe-$method" moe "$method" \
            --contexts 4096 16384 --prefill 256 1024 4096 --batches 1 4 8 --repeats 6 --gpm
        bash "$repo/run_physical.sh" "physical-moe-$method-operators" moe "$method" \
            --eager-operators --contexts 16384 --prefill 1024 --batches 1 8 --repeats 5
    done
    ;;
transfer)
    script=poc_flashvep/pd_sd_composability_discovery/sglang_campaign.sh
    for method in ar eagle3 dflash; do
        bash "$script" run dp "$method" sglang-mixed8192 --chunk-tokens 8192 --mixed-chunk --limit 64 "${main_cases[@]}" || true
        bash "$script" run dp "$method" sglang-mixed512 --chunk-tokens 512 --mixed-chunk --limit 64 "${main_cases[@]}" || true
    done
    bash "$script" run dp eagle3 sglang-mixed512-adaptive --chunk-tokens 512 --mixed-chunk \
        --adaptive-speculation --limit 64 "${main_cases[@]}" || true
    ;;
transfer-screen)
    script=poc_flashvep/pd_sd_composability_discovery/sglang_campaign.sh
    for method in ar eagle3 dflash; do
        if [[ ! -f "$root/dense-dp-$method-sglang-mixed512/state/complete.json" ]]; then
            bash "$script" run dp "$method" sglang-screen512 --chunk-tokens 512 --mixed-chunk \
                --limit 32 "${main_cases[@]}" || true
        fi
    done
    ;;
natural)
    for method in ar eagle3 dflash; do
        cap=$(best | awk -v key="$method" '$1 == key && $2 == "short" {print $3}')
        if [[ -z "$cap" ]]; then cap=512; fi
        cases=(
            --case "longbench:$root/workloads/longbench-natural-n64.json:1.10" --natural-case longbench
            --case "summarization:$root/workloads/govreport-natural-n32.json:1.10" --natural-case summarization
            --case "reasoning:$root/workloads/gsm8k-natural-n64.json:4" --natural-case reasoning
            --case "code:$root/workloads/humaneval-natural-n32.json:4" --natural-case code
            --case "sharegpt:$root/workloads/sharegpt-natural.json:4" --natural-case sharegpt
        )
        for placement in dp pd; do
            options=()
            chosen=$cap
            if [[ "$placement" == pd ]]; then
                chosen=8192
                if [[ "$method" == dflash ]]; then options=(--independent-d-batch-tokens 8192 --omit-p-dflash-query); fi
            fi
            run "dense-$placement-$method-natural" dense "$placement" "$method" "$chosen" 5,6 \
                "${options[@]}" "${cases[@]}"
        done
    done
    ;;
residual)
    probe=(--max-seqs 1 --limit 32 --observe --case "prefill16:$fixed/16384x128-n128.json:1.10")
    run residual-dense-prefill-ar dense prefill ar 8192 5 "${probe[@]}"
    run residual-dense-prefill-eagle3-k3 dense prefill eagle3 8192 5 "${probe[@]}"
    run residual-dense-prefill-eagle3-k1 dense prefill eagle3 8192 5 --draft-tokens 1 "${probe[@]}"
    ;;
ablation)
    for method in ar eagle3 dflash; do
        cap=$(best | awk -v key="$method" '$1 == key && $2 == "long" {print $3}')
        if [[ -z "$cap" ]]; then cap=512; fi
        cases=()
        for size in 16 64 256 512; do
            cases+=(--case "long-o$size:$root/workloads/long-out$size.json:1.85")
        done
        run "ablate-dense-dp-$method-c$cap" dense dp "$method" "$cap" 5,6 --limit 32 "${cases[@]}" \
            --case "context32:$fixed/32768x128-n128.json:0.925" \
            --case "context4:$root/workloads/short-out128.json:1.85"
    done
    ;;
apc)
    for method in ar eagle3 dflash; do
        cap=$(best | awk -v key="$method" '$1 == key && $2 == "long" {print $3}')
        if [[ -z "$cap" ]]; then cap=512; fi
        hotset=(--limit 64 --case "hotset:$prior/workloads/16384x128-hotset-n64.json:1.85")
        run "apc-dense-dp-$method-c$cap-off" dense dp "$method" "$cap" 5,6 "${hotset[@]}"
        run "apc-dense-dp-$method-c$cap-on" dense dp "$method" "$cap" 5,6 --apc "${hotset[@]}"
    done
    ;;
*)
    printf 'Unknown confirmation phase %s\n' "$phase" >&2
    exit 2
    ;;
esac
