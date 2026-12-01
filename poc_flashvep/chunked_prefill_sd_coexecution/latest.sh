#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: latest.sh smoke|observe|evaluate|joint}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
assets="$server/h200_composability_runs"
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root"
export PDSD_COMPILER_RUNTIME="$server/mllm_epd_runtime_env"
export COEXEC_MRV2=1
unset VLLM_USE_V2_MODEL_RUNNER
read -r PDSD_RUNTIME < "$root/runtime-candidates/vllm034/path.txt"
export PDSD_RUNTIME
read -r CUDA_HOME < "$assets/runtime-candidates/sglang/toolkit-path.txt"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export NVCC_CCBIN="$PDSD_COMPILER_RUNTIME/bin/x86_64-conda-linux-gnu-g++"
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=16384

frozen="$server/h200_resource_pd_runs/frozen"
runner=poc_flashvep/pd_sd_composability_discovery/run.sh

serve() {
    local method=$1 mode=$2 cap=$3 av=$4 version=$5
    shift 5
    local nominal=$cap epoch="v2-dense-$mode-$method-c$cap-$av-$version" gib blocks
    local -a options=()
    if [[ -f "$root/$epoch/state/complete.json" || -f "$root/$epoch/state/failure.json" ]]; then return; fi
    # V2 separates target scheduling and drafter workspace. Keep enough
    # draft space for 128 trained blocks without enlarging the target cap.
    nominal=$((cap > 2048 ? cap : 2048))
    read -r gib blocks < <(awk -v decoder="$method" '$1 == decoder {print $2, $3}' "$assets/factorial_cache_gib.tsv")
    if [[ "$av" == native-av ]]; then options+=(--native-adaptive-verification); fi
    printf '%s START %s\n' "$(date -Is)" "$epoch"
    if bash "$runner" "$epoch" 5,6 dense "$mode" "$method" \
        --batch-tokens "$nominal" --scheduled-target-cap "$cap" --cache-gib "$gib" --target-blocks "$blocks" \
        "${options[@]}" "$@" > "$root/$epoch.launch.log" 2>&1; then
        printf '%s DONE  %s\n' "$(date -Is)" "$epoch"
    else
        printf '%s FAIL  %s\n' "$(date -Is)" "$epoch"
    fi
}

if [[ "$phase" == smoke ]]; then
    small=(--limit 8 --case "smoke:$frozen/4096x256-n128.json:5.912")
    serve ar dp 512 fixed smoke "${small[@]}"
    if [[ ! -f "$root/v2-dense-dp-ar-c512-fixed-smoke/state/complete.json" ]]; then exit 1; fi
    for method in eagle3 dflash; do
        serve "$method" dp 512 fixed smoke "${small[@]}"
        serve "$method" dp 512 native-av smoke "${small[@]}"
    done
elif [[ "$phase" == evaluate ]]; then
    cases=(--case "long:$frozen/16384x128-n128.json:1.85"
           --case "short:$frozen/4096x256-n128.json:5.912")
    for method in ar eagle3 dflash; do
        if [[ ! -f "$root/v2-dense-dp-$method-c512-fixed-smoke/state/complete.json" ]]; then continue; fi
        for cap in 128 256 512 8192; do
            serve "$method" dp "$cap" fixed evaluation "${cases[@]}"
            if (( cap >= 256 )) && [[ -f "$root/v2-dense-dp-$method-c512-native-av-smoke/state/complete.json" ]]; then
                serve "$method" dp "$cap" native-av evaluation "${cases[@]}"
            fi
        done
        controls=()
        if [[ "$method" == dflash ]]; then controls=(--prefill-context-only); fi
        serve "$method" pd 8192 fixed evaluation "${cases[@]}" "${controls[@]}"
        if [[ -f "$root/v2-dense-dp-$method-c512-native-av-smoke/state/complete.json" ]]; then
            serve "$method" pd 8192 native-av evaluation "${cases[@]}" "${controls[@]}"
        fi
    done
elif [[ "$phase" == observe ]]; then
    for method in eagle3 dflash; do
        if [[ ! -f "$root/v2-dense-dp-$method-c512-fixed-smoke/state/complete.json" ]]; then continue; fi
        serve "$method" dp 128 fixed probe --limit 32 --observe-v2-draft \
            --case "long:$frozen/16384x128-n128.json:1.85"
    done
elif [[ "$phase" == joint ]]; then
    cases=(--case "long:$frozen/16384x128-n128.json:1.85"
           --case "short:$frozen/4096x256-n128.json:5.912")
    if [[ -f "$root/runtime-candidates/vllm034/nixl152-overlay.txt" ]]; then
        for method in ar eagle3 dflash; do
            controls=()
            if [[ "$method" == dflash ]]; then controls=(--prefill-context-only); fi
            COEXEC_V2_KV_LAYOUT=BLHNC serve "$method" pd 8192 fixed blhnc "${cases[@]}" "${controls[@]}"
            if [[ "$method" != ar && -f "$root/v2-dense-pd-$method-c8192-fixed-blhnc/state/complete.json" ]]; then
                COEXEC_V2_KV_LAYOUT=BLHNC serve "$method" pd 8192 native-av blhnc "${cases[@]}" "${controls[@]}"
            fi
        done
    fi
    for method in ar eagle3 dflash; do
        if [[ ! -f "$root/v2-dense-dp-$method-c512-fixed-smoke/state/complete.json" ]]; then continue; fi
        for cap in 128 256; do
            serve "$method" dp 8192 fixed "mixed$cap" --mixed-chunk-cap "$cap" "${cases[@]}"
            if [[ -f "$root/v2-dense-dp-$method-c512-native-av-smoke/state/complete.json" ]]; then
                serve "$method" dp 8192 native-av "mixed$cap" --mixed-chunk-cap "$cap" "${cases[@]}"
            fi
        done
    done
else
    exit 2
fi
