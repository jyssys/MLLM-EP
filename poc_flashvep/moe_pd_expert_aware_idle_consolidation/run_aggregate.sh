#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "../h200_moe_expert_aware_runs")
runtime=$(realpath "../mllm_epd_runtime_env")
models=$(realpath "../h200_resource_pd_runs")
frozen=$(realpath "../h200_moe_idle_runs/frozen")
layout=${1:?Choose dp2, ep2, tp2, packed, or packed-high}
port=${2:?Specify the first server port}
python="$runtime/bin/python"
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$models/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
epoch="$work/control-$layout"
cases=()

case "$layout" in
    dp2) budget=2048; cache=64; options=(--layout-audit) ;;
    ep2|tp2) budget=8192; cache=84; options=(--layout-audit) ;;
    packed|packed-high)
        count=64
        rate=2.314
        if [[ "$layout" == packed-high ]]; then
            count=128
            rate=3.215
        fi
        layout=pd
        budget=16384
        cache=48
        options=(--cross-layer-blocks)
        for output in 64 128; do
            trace="$work/outputs/fixed$output-n$count.json"
            cases+=(--case "native_$output:$trace:$rate")
            for limit in 1 2; do
                arm="fifo_${output}_cap$limit"
                cases+=(--case "$arm:$trace:$rate" --dispatch-case "$arm:1:2:$limit")
            done
        done
        ;;
    *) printf 'Unexpected control %s\n' "$layout" >&2; exit 2 ;;
esac
if [[ "${#cases[@]}" == 0 ]]; then
    cases+=(--case "near16:$work/outputs/fixed16-n64.json:2.314"
        --case "high16:$work/outputs/fixed16-n64.json:3.215")
fi

"$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$epoch" --devices 5,6 --wall-seconds 2400 -- \
    "$python" -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.study \
    --layout "$layout" --model "$models/models/qwen3-30b-a3b" --out "$epoch/online" \
    --batch-tokens "$budget" --cache-gib "$cache" --port "$port" --latency-only \
    --p-cpus 1,3,5,7,9,11,13,15 --d-cpus 17,19,21,23,25,27,29,31 \
    --client-cpus 33,35,37,39 --decode-io-cpus 41,43 \
    --case "prime:$frozen/16384x16-n24.json:2.314" "${options[@]}" "${cases[@]}"
