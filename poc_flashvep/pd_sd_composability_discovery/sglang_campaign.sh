#!/usr/bin/env bash
set -uo pipefail

phase=${1:?Use smoke or online}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_composability_runs"}
assets=${PDSD_ASSET_ROOT:-"$root"}
runtime=${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}
prior=${PDSD_INPUT_ROOT:-"$server/h200_resource_pd_runs"}
marker="$assets/runtime-candidates/sglang/path.txt"
if [[ ! -f "$marker" ]]; then exit 0; fi
read -r alternate < "$marker"
if [[ ! -s "$assets/runtime-candidates/sglang/server-help.txt" ]]; then exit 0; fi
export XDG_CACHE_HOME="$alternate/cache"
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PATH="$alternate/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export NVCC_CCBIN="$CXX"
cuda_candidates=("$alternate"/lib/python*/site-packages/nvidia/cu13)
kit_marker="$assets/runtime-candidates/sglang/toolkit-path.txt"
if [[ -f "$kit_marker" ]]; then
    read -r kit < "$kit_marker"
    cuda_candidates=("$kit")
fi
if [[ -x "${cuda_candidates[0]}/bin/nvcc" ]]; then
    export CUDA_HOME="${cuda_candidates[0]}"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
export SGLANG_ENABLE_JIT_DEEPGEMM=0

serve() {
    local arch=$1
    local method=$2
    local suffix=$3
    shift 3
    local epoch="dense-$arch-$method-$suffix"
    local options=()
    [[ ! -e "$root/$epoch/state/complete.json" && ! -e "$root/$epoch/state/failure.json" ]] || return 0
    case "$method" in
        eagle3) options=(--draft "$assets/model-assets/dense-sglang-eagle3") ;;
        dflash) options=(--draft "$assets/model-assets/dense-dflash") ;;
    esac
    "$runtime/bin/python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
        --run-dir "$root/$epoch" --devices 5,6 --wall-seconds "${PDSD_WALL_SECONDS:-650}" -- \
        taskset --cpu-list 33,35,37,39 "$runtime/bin/python" -u -m poc_flashvep.pd_sd_composability_discovery.sglang_serving \
        --python "$alternate/bin/python" --out "$root/$epoch/result" --model "$prior/models/qwen3-8b" \
        --mode "$arch" --method "$method" "${options[@]}" "$@" > "$root/$epoch.launch.log" 2>&1
}

smoke_name() {
    local method=$1
    local stage
    for stage in sglang-smoke sglang-retry-smoke sglang-toolchain-smoke sglang-router-smoke; do
        if [[ ! -e "$root/dense-pd-$method-$stage/state/failure.json" ]]; then
            printf '%s\n' "$stage"
            return
        fi
    done
    printf 'sglang-router-smoke\n'
}

if [[ "$phase" == smoke ]]; then
    smoke=(--limit 8 --case "smoke:$prior/frozen/4096x128-n64.json:3.0")
    ar_smoke=$(smoke_name ar)
    serve pd ar "$ar_smoke" "${smoke[@]}"
    if [[ ! -f "$root/dense-pd-ar-$ar_smoke/state/complete.json" ]]; then
        echo "INCONCLUSIVE_RUNTIME Native SGLang PD AR did not pass its smoke" >&2
        exit 0
    fi
    for method in dflash eagle3; do
        serve pd "$method" "$(smoke_name "$method")" "${smoke[@]}"
    done
elif [[ "$phase" == online ]]; then
    read -r middle upper budget < "$assets/factorial_contract.txt" || exit 1
    cases=(--limit 128 --case "l16-o128-medium:$prior/frozen/16384x128-n128.json:1.85"
           --case "l4-o256-medium:$prior/frozen/4096x256-n128.json:$middle")
    for method in ar eagle3 dflash; do
        smoke_suffix=$(smoke_name "$method")
        if [[ -f "$root/dense-pd-$method-$smoke_suffix/state/complete.json" ]]; then
            serve dp "$method" sglang "${cases[@]}"
            serve pd "$method" sglang "${cases[@]}"
        else
            echo "NOT_RUN SGLang $method factorial after its PD smoke did not qualify" >&2
        fi
    done
elif [[ "$phase" == run ]]; then
    shift
    serve "$@"
fi
