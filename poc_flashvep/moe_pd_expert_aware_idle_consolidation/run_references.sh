#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "../h200_moe_expert_aware_runs")
runtime=$(realpath "../mllm_epd_runtime_env")
models=$(realpath "../h200_resource_pd_runs")
frozen=$(realpath "../h200_moe_idle_runs/frozen")
mode=${1:?Choose p8192, p16384, or decode}
port=${2:?Specify the first server port}
python="$runtime/bin/python"
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$models/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
epoch="$work/reference-$mode"
options=()
pnat=$(realpath "../h200_moe_protected_runs/frozen/longx128-n64-s20261201.json")

case "$mode" in
    p8192|p16384)
        layout=prefill
        devices=5
        budget=${mode#p}
        options+=(--case "fixed16k:$work/outputs/fixed16-n128.json:5"
            --case "natural:$pnat:6")
        ;;
    decode)
        layout=pd
        devices=5,6
        budget=16384
        options+=(--case "prime:$frozen/16384x16-n24.json:2.314"
            --decode-sizes 1 2 4 8 16)
        for output in 16 64 128; do
            options+=(--decode-case "decode$output:$work/outputs/fixed$output-n64.json:2.314")
        done
        ;;
    *) printf 'Unexpected reference mode %s\n' "$mode" >&2; exit 2 ;;
esac

"$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$epoch" --devices "$devices" --wall-seconds 2400 -- \
    "$python" -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.study \
    --layout "$layout" --model "$models/models/qwen3-30b-a3b" --out "$epoch/online" \
    --batch-tokens "$budget" --d-batch-tokens 16384 --cache-gib 48 --port "$port" \
    --p-cpus 1,3,5,7,9,11,13,15 --d-cpus 17,19,21,23,25,27,29,31 \
    --client-cpus 33,35,37,39 --latency-only "${options[@]}"
