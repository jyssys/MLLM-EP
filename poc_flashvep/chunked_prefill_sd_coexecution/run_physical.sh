#!/usr/bin/env bash
set -euo pipefail

epoch=${1:?Usage: run_physical.sh EPOCH dense|moe ar|eagle3|dflash OPTIONS}
family=${2:?}
method=${3:?}
shift 3
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
runtime=${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}
prior="${PDSD_INPUT_ROOT:-"$server/h200_resource_pd_runs"}"
assets="$server/h200_composability_runs/model-assets"
case "$family" in
    dense) target=qwen3-8b ;;
    moe) target=qwen3-30b-a3b ;;
    *) exit 2 ;;
esac
draft=()
case "$family/$method" in
    dense/eagle3) draft=(--draft "$server/h200_hybrid_runs/model-assets/qwen3-8b-eagle3" --draft-tokens 3) ;;
    moe/eagle3) draft=(--draft "$assets/moe-eagle3" --draft-tokens 1) ;;
    */dflash) draft=(--draft "$assets/$family-dflash") ;;
    */ar) ;;
    *) exit 2 ;;
esac
mkdir -p "$root"
if [[ -f "$root/$epoch/state/complete.json" ]]; then exit 0; fi
if [[ -e "$root/$epoch/state/failure.json" ]]; then exit 1; fi
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_KV_CACHE_LAYOUT=HND VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
py="$runtime/bin/python"
exec "$py" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$root/$epoch" --devices 5 --wall-seconds 4500 -- \
    taskset --cpu-list 1,3,5,7,9,11,13,15 "$py" -u -m poc_flashvep.chunked_prefill_sd_coexecution.mixed_forward \
    --source "$prior/frozen/32768x128-n128.json" --out "$root/$epoch/physical.jsonl" \
    --model "$prior/models/$target" --method "$method" "${draft[@]}" "$@"
