#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage from the isolated checkout: bash path/to/run.sh TRACK NEW_EPOCH_NAME" >&2
    exit 2
fi
track=$1
epoch=$2
server_root=${HYBRID_SERVER_ROOT:-$(realpath ..)}
storage=${HYBRID_RUN_ROOT:-"$server_root/h200_hybrid_runs"}
runtime=${HYBRID_RUNTIME_ROOT:-"$server_root/mllm_epd_runtime_env"}
prior=${HYBRID_DENSE_ROOT:-"$server_root/h200_resource_pd_runs"}
loop_runtime=${HYBRID_LOOP_RUNTIME:-/home1/irteam/ddn/envs/kvp_tf453}
inputs="$prior/frozen"
assets="$storage/model-assets"
target="$prior/models/qwen3-8b"
draft="$assets/qwen3-0.6b"
out="$storage/$epoch"
package=poc_flashvep.disaggregated_hybrid_inference_discovery
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
py="$runtime/bin/python"
mkdir -p "$storage"

lease() {
    local devices=$1 wall=$2
    shift 2
    "$py" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
        --run-dir "$out" --devices "$devices" --wall-seconds "$wall" -- "$@"
}

online() {
    local state=$1
    shift
    lease 5,6 4500 taskset --cpu-list 33,35,37,39 "$py" -m "$package.native_pd" \
        --model "$target" --out "$out/result" --port 28741 --latency-only \
        --cross-layer-blocks --independent-d-batch-tokens 8192 "$@" --case "prime:$inputs/16384x16-n24.json:2.6" \
        --case "short_near_$state:$inputs/16384x16-n128.json:1.85" \
        --case "short_high_$state:$inputs/16384x16-n128.json:2.6" \
        --case "long_near_$state:$inputs/16384x128-n128.json:1.85" \
        --case "natural_$state:$inputs/natural-n128.json:2.3" --natural-case "natural_$state" \
        --case "fifo_short_near_$state:$inputs/16384x16-n128.json:1.85" --fifo-case "fifo_short_near_$state" \
        --case "fifo_short_high_$state:$inputs/16384x16-n128.json:2.6" --fifo-case "fifo_short_high_$state" \
        --case "fifo_long_near_$state:$inputs/16384x128-n128.json:1.85" --fifo-case "fifo_long_near_$state" \
        --case "fifo_natural_$state:$inputs/natural-n128.json:2.3" \
        --fifo-case "fifo_natural_$state" --natural-case "fifo_natural_$state"
}

case "$track" in
    native)
        online ar
        ;;
    native-spec)
        online same_draft --draft "$draft" --spec-placement both
        ;;
    native-ngram)
        online ngram --ngram
        ;;
    native-eagle)
        online eagle --draft "$assets/qwen3-8b-eagle3" --draft-method eagle3 --spec-placement both --draft-tokens 3
        ;;
    p-capacity)
        lease 5 1200 taskset --cpu-list 33,35,37,39 "$py" -m "$package.native_pd" \
            --mode prefill --model "$target" --out "$out/result" --port 28741 --latency-only \
            --case "p16:$inputs/16384x16-n128.json:8"
        ;;
    aggregate)
        lease 5,6 2400 taskset --cpu-list 33,35,37,39 "$py" -m "$package.native_pd" \
            --mode dp --model "$target" --out "$out/result" --port 28741 --latency-only \
            --case "short_high:$inputs/16384x16-n128.json:2.6" \
            --case "long_near:$inputs/16384x128-n128.json:1.85" \
            --case "natural:$inputs/natural-n128.json:2.3" --natural-case natural
        ;;
    profile)
        lease 5,6 2400 taskset --cpu-list 33,35,37,39 "$py" -m "$package.native_pd" \
            --model "$target" --out "$out/result" --port 28741 --cross-layer-blocks \
            --case "short:$inputs/16384x16-n64.json:2.6" --profile-case short \
            --activity-library "$prior/libpd_kernel_activity.so"
        ;;
    physical|physical-natural|physical-moe|physical-oneshot)
        traces=(--trace "$inputs/16384x16-n24.json" --trace "$inputs/16384x128-n24.json"
                --trace "$inputs/4096x64-n24.json" --trace "$inputs/8192x64-n24.json")
        flags=(--rows 6 --blocks 2 4 8 --attention fa3)
        if [[ "$track" == physical-natural ]]; then
            traces=(--trace "$inputs/natural-n24.json")
            flags=(--rows 12 --blocks 4 8 --attention fa3 --natural --diagnose)
        elif [[ "$track" == physical-moe ]]; then
            target="$prior/models/qwen3-30b-a3b"
            traces=(--trace "$inputs/16384x16-n24.json" --trace "$inputs/16384x128-n24.json")
            flags=(--rows 4 --blocks 4 8 --attention fa3 --diagnose)
        elif [[ "$track" == physical-oneshot ]]; then
            traces=(--trace "$inputs/16384x16-n24.json" --trace "$inputs/4096x16-n24.json")
            flags=(--rows 24 --blocks 4 8 16 --attention fa3 --modes early_once early_bounded --diagnose
                   --capture "$prior/libpd_kernel_activity.so")
        fi
        lease 5,6 4500 taskset --cpu-list 1,3,5,7,17,19,21,23 "$py" -u -m "$package.physical_spec" \
            --target "$target" --draft "$draft" --out "$out/results.jsonl" "${traces[@]}" "${flags[@]}"
        ;;
    loop)
        snapshot=${HYBRID_HUGINN_PATH:-"$HOME/.cache/huggingface/hub/models--tomg-group-umd--huginn-0125/snapshots/bb6621b65e90b6a4b9b29ef88dc83866d450470c"}
        lease 5,6 4000 taskset --cpu-list 1,3,5,7,17,19,21,23 \
            env HF_MODULES_CACHE="$storage/huginn-hf-modules" "$loop_runtime/bin/python" -u -m "$package.loop_cache" \
            --model "$snapshot" --manifest "$server_root/h200_eada_runs/longbench/qwen_128.json" \
            --out "$out/results.jsonl" --lengths 256 1024 2048 --count 4
        ;;
    visual|visual-natural|visual-ablation)
        vision_target=${HYBRID_VISION_TARGET:-"$server_root/mllm_epd_autosetup/hf_cache/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"}
        mixed="$server_root/h200_epd_modality_runs/dataset"
        flags=()
        if [[ "$track" == visual-natural ]]; then flags=(--natural); fi
        wall=4100
        if [[ "$track" == visual-ablation ]]; then
            flags=(--natural --once-repeats 3)
            wall=4600
        fi
        lease 4,5,6 "$wall" taskset --cpu-list 1,3,5,7,9,11,17,19,21,23,25,27 "$py" -u -m "$package.visual_spec" \
            --target "$vision_target" --vision-draft "$assets/qwen25-vl-3b" --text-draft "$assets/qwen25-0.5b" \
            --manifest "$mixed/main400_mix_n24.json" --manifest "$mixed/natural_very_long_n24.json" \
            --out "$out/results.jsonl" --rows 4 --output 16 "${flags[@]}"
        ;;
    *)
        echo "Unknown track: $track" >&2
        exit 2
        ;;
esac
