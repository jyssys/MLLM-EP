#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 )); then
    echo "Usage: bash run.sh EPOCH DEVICES dense|moe dp|pd|prefill|hybrid ar|eagle3|dflash OPTIONS" >&2
    exit 2
fi
epoch=$1
devices=$2
family=$3
mode=$4
method=$5
shift 5
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
run_root=${PDSD_RUN_ROOT:-"$server/h200_composability_runs"}
runtime=${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}
prior=${PDSD_INPUT_ROOT:-"$server/h200_resource_pd_runs"}
case "$family" in
  dense) model=qwen3-8b ;;
  moe) model=qwen3-30b-a3b ;;
  *) exit 2 ;;
esac
draft=()
case "$family/$method" in
  dense/eagle3) draft=(--draft "$server/h200_hybrid_runs/model-assets/qwen3-8b-eagle3") ;;
  */eagle3|*/dflash) draft=(--draft "$run_root/model-assets/$family-$method") ;;
  */ar) ;;
  *) exit 2 ;;
esac
mkdir -p "$run_root"
py="$runtime/bin/python"
compiler=${PDSD_COMPILER_RUNTIME:-"$runtime"}
export PATH="$runtime/bin:$PATH" CC="$compiler/bin/x86_64-conda-linux-gnu-gcc" CXX="$compiler/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export VLLM_KV_CACHE_LAYOUT="${COEXEC_V2_KV_LAYOUT:-HND}" VLLM_USE_FLASHINFER_SAMPLER=0
if [[ "${COEXEC_MRV2:-0}" != 1 ]]; then export VLLM_USE_V2_MODEL_RUNNER=0; fi
if [[ "${COEXEC_MRV2:-0}" == 1 && "$mode" == pd && -f "$run_root/runtime-candidates/vllm034/nixl152-overlay.txt" ]]; then
    read -r PDSD_NIXL_OVERLAY < "$run_root/runtime-candidates/vllm034/nixl152-overlay.txt"
    export PDSD_NIXL_OVERLAY PYTHONPATH="$PDSD_NIXL_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
fi
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
for argument in "$@"; do
    if [[ "$argument" == FLASHINFER ]]; then
        curand_headers=("$runtime"/lib/python*/site-packages/nvidia/curand/include)
        if [[ -f "${curand_headers[0]}/curand.h" ]]; then
            export CPATH="$runtime/targets/x86_64-linux/include:${curand_headers[0]}${CPATH:+:$CPATH}"
        fi
    fi
done
lease=(--run-dir "$run_root/$epoch" --devices "$devices" --wall-seconds "${PDSD_WALL_SECONDS:-5500}")
IFS=, read -r -a assigned <<< "$devices"
driver_cpus=33,35,37,39
if (( ${#assigned[@]} >= 4 )); then driver_cpus=49,51,53,55; fi
if (( ${#assigned[@]} == 8 )) && [[ "$devices" != 0,1,2,3,4,5,6,7 ]]; then
    echo "The eight-worker affinity map requires physical H200 order 0,1,2,3,4,5,6,7" >&2
    exit 2
fi
serving=(taskset --cpu-list "$driver_cpus" "$py" -u -m poc_flashvep.pd_sd_composability_discovery.serving
         --out "$run_root/$epoch/result" --model "$prior/models/$model" --mode "$mode" --method "$method" "${draft[@]}" "$@")
exec "$py" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch "${lease[@]}" -- "${serving[@]}"
