#!/usr/bin/env bash
set -euo pipefail

epoch=${1:?Usage: run_physical.sh EPOCH GPU ar|eagle3|dflash OPTIONS}
devices=${2:?}
method=${3:?}
shift 3
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$here/../.."
server=${PHASE_SERVER:-$(dirname -- "$PWD")}
root=${PHASE_RUN_ROOT:-"$server/h200_sd_phase_straggler_runs"}
runtime=${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}
prior="$server/h200_resource_pd_runs"
draft=()
case "$method" in
    eagle3) draft=(--draft "$server/h200_hybrid_runs/model-assets/qwen3-8b-eagle3") ;;
    dflash) draft=(--draft "$server/h200_composability_runs/model-assets/dense-dflash") ;;
    ar) ;;
    *) exit 2 ;;
esac
read -r gib blocks < <(awk -v method="$method" '$1 == method {print $2, $3}' "$server/h200_composability_runs/factorial_cache_gib.tsv")
export PATH="$runtime/bin:$PATH" CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_KV_CACHE_LAYOUT=HND VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 PYTHONDONTWRITEBYTECODE=1
unset COEXEC_MIXED_CAP
py="$runtime/bin/python"
exec "$py" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$root/$epoch" --devices "$devices" --wall-seconds 2700 -- \
    taskset --cpu-list 1,3,5,7,9,11,13,15 "$py" -u -m poc_flashvep.sd_phase_straggler_discovery.physical \
    --out "$root/$epoch/physical.jsonl" --trace "$prior/frozen/32768x128-n128.json" \
    --model "$prior/models/qwen3-8b" --cache-gib "$gib" --target-blocks "$blocks" \
    --method "$method" "${draft[@]}" "$@"
