#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "../h200_moe_expert_aware_runs")
runtime=$(realpath "../mllm_epd_runtime_env")
models=$(realpath "../h200_resource_pd_runs")
frozen=$(realpath "../h200_moe_idle_runs/frozen")
cohorts="$work/outputs"
mode=${1:?Choose clean, ready, cupti, cupti16, or persistence}
port=${2:?Specify the first server port}
package=poc_flashvep.moe_pd_expert_aware_idle_consolidation
python="$runtime/bin/python"
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$models/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
epoch="$work/online-$mode"
cases=(--case "prime:$frozen/16384x16-n24.json:2.314")
options=()

case "$mode" in
    clean|ready)
        if [[ "$mode" == ready ]]; then
            options+=(--d-scheduler-cls "$package.scheduler_trace.DecodeReadyClock"
                --d-token-clock "$epoch/d_steps.jsonl")
        else
            options+=(--latency-only)
        fi
        for output in 16 32 64 128 256; do
            trace="$cohorts/fixed$output-n64.json"
            cases+=(--case "native_$output:$trace:2.314")
            if [[ "$mode" == clean ]]; then
                cases+=(--case "fifo_$output:$trace:2.314" --dispatch-case "fifo_$output:1:2:1")
            fi
        done
        natural=$(realpath "../h200_moe_protected_runs/frozen/longx128-n64-s20261201.json")
        cases+=(--case "native_natural:$natural:2.314" --natural-case native_natural)
        if [[ "$mode" == clean ]]; then
            cases+=(--case "fifo_natural:$natural:2.314" --natural-case fifo_natural --dispatch-case fifo_natural:1:2:1)
            for output in 64 128; do
                trace="$cohorts/fixed$output-n64.json"
                cases+=(--case "high_$output:$trace:3.215")
                for admit in 1 2 4; do
                    label="fifo_${output}_cap$admit"
                    cases+=(--case "$label:$trace:2.314" --dispatch-case "$label:1:2:$admit")
                done
                cases+=(--case "credit_$output:$trace:2.314" --dispatch-case "credit_$output:1:0:1")
            done
        else
            for output in 64 128; do
                cases+=(--case "high_$output:$cohorts/fixed$output-n64.json:3.215")
            done
        fi
        ;;
    cupti)
        export PD_ACTIVITY_BUFFER_MIB=1024
        options+=(--latency-only --activity-library "$models/libpd_kernel_activity.so"
            --profile near64 --nixl-observer-source "$(realpath ../h200_moe_idle_runs/nixl_ready_d76e9785.py)")
        cases+=(--case "near64:$cohorts/fixed64-n128.json:2.314")
        ;;
    cupti16)
        export PD_ACTIVITY_BUFFER_MIB=1024
        options+=(--latency-only --activity-library "$models/libpd_kernel_activity.so"
            --profile high16)
        cases+=(--case "high16:$cohorts/fixed16-n128.json:3.215")
        ;;
    persistence)
        options+=(--latency-only)
        trace=$(realpath "../h200_moe_protected_runs/frozen/16384x16-n512-s20261203.json")
        cases+=(--case "native_n512_before:$trace:2.314"
            --case "fifo_n512:$trace:2.314" --dispatch-case fifo_n512:1:2:1
            --case "native_n512_after:$trace:2.314")
        ;;
    *) printf 'Unexpected experiment mode %s\n' "$mode" >&2; exit 2 ;;
esac

"$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$epoch" --devices 5,6 --wall-seconds 3300 -- \
    "$python" -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.study \
    --layout pd --model "$models/models/qwen3-30b-a3b" --out "$epoch/online" \
    --batch-tokens 16384 --d-batch-tokens 16384 --cache-gib 48 --port "$port" \
    --p-cpus 1,3,5,7,9,11,13,15 --d-cpus 17,19,21,23,25,27,29,31 \
    --client-cpus 33,35,37,39 --decode-io-cpus 41,43 "${options[@]}" "${cases[@]}"
