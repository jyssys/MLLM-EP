#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "../h200_moe_expert_aware_runs")
runtime=$(realpath "../mllm_epd_runtime_env")
models=$(realpath "../h200_resource_pd_runs")
corpus=$(realpath "../h200_moe_idle_runs/frozen")
mode=${1:?Specify a physical epoch name}
shift
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$models/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
python="$runtime/bin/python"
package=poc_flashvep.moe_pd_expert_aware_idle_consolidation

case "$mode" in
    prefill-clean) options=(--mode profile --repeats 3) ;;
    routed-profiles) options=(--mode profile --capture) ;;
    matched-clean) options=(--mode matched --groups "$work/matched_groups.json" --repeats 4) ;;
    matched-route-audit) options=(--mode matched --groups "$work/matched_groups.json" --capture) ;;
    causal-clean) options=(--mode matched --groups "$work/causal_groups.json" --lengths 16384 --repeats 3) ;;
    operator-audit) options=(--mode operator --groups "$work/matched_groups.json"
        --activity-library "$models/libpd_kernel_activity.so") ;;
    *) printf 'Unexpected physical epoch %s\n' "$mode" >&2; exit 2 ;;
esac
epoch="$work/$mode"
"$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$epoch" --devices 6 --wall-seconds 2700 -- \
    taskset --cpu-list 17,19,21,23,25,27,29,31 "$python" -m "$package.physical" \
    --model "$models/models/qwen3-30b-a3b" --corpus "$corpus" --out "$epoch/measure" "${options[@]}" "$@"
