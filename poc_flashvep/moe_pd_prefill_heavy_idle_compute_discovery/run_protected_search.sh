#!/usr/bin/env bash
set -euo pipefail

variant=${1:?Specify fifo, fence, packed, page64, push or receive}
runs=$(realpath -m "${2:?Specify the new run root}")
prior=$(realpath "${3:?Specify the original H200 resource run root}")
runtime=$(realpath "${4:?Specify the pinned Python prefix}")
inputs=$(realpath "${5:?Specify the frozen prompts directory}")

export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"

python="$runtime/bin/python"
package=poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery
main="$inputs/16384x16-n64.json"
prime="$inputs/16384x16-n24.json"
high=3.215
near=2.314

run() {
    local name=$1 d_budget=$2 port=$3
    shift 3
    local folder="$runs/$name"
    "$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
        --run-dir "$folder" --devices 5,6 --wall-seconds 1500 -- \
        "$python" -m "$package.study" --layout pd --model "$prior/models/qwen3-30b-a3b" \
        --out "$folder/online" --batch-tokens 16384 --d-batch-tokens "$d_budget" --cache-gib 48 \
        --port "$port" --case "prime:$prime:$high" "$@"
}

case "$variant" in
    fifo)
        run fifo-screen-b16384 16384 19740 \
            --case "native_high:$main:$high" \
            --case "paced_high:$main:$high" --gate-case paced_high:2:1 \
            --case "fifo_cap1_high:$main:$high" --dispatch-case fifo_cap1_high:1:2:1 \
            --case "fifo_matched_high:$main:$high" --dispatch-case fifo_matched_high:1:0:1 \
            --case "fifo_cap2_high:$main:$high" --dispatch-case fifo_cap2_high:1:2:2 \
            --case "fifo_credit2_high:$main:$high" --dispatch-case fifo_credit2_high:2:1:1 \
            --case "native_near:$main:$near" \
            --case "fifo_cap1_near:$main:$near" --dispatch-case fifo_cap1_near:1:2:1 \
            --case "fifo_matched_near:$main:$near" --dispatch-case fifo_matched_near:1:0:1 \
            --case "fifo_cap2_near:$main:$near" --dispatch-case fifo_cap2_near:1:2:2 \
            --case "native_high_after:$main:$high"
        ;;
    fence)
        run fence-screen-b4096 4096 19760 \
            --d-scheduler-cls "$package.decode_priority_scheduler.DecodePriorityScheduler" \
            --case "native_high:$main:$high" \
            --case "fence_high:$main:$high" --route-case fence_high:2 \
            --case "native_near:$main:$near" \
            --case "fence_near:$main:$near" --route-case fence_near:2 \
            --case "native_high_after:$main:$high"
        ;;
    packed|page64)
        if test "$variant" = packed; then
            layout=(--cross-layer-blocks)
            port=19900
        else
            layout=(--block-size 64)
            port=19920
        fi
        run "transport-$variant-b4096" 4096 "$port" "${layout[@]}" --layout-audit \
            --d-scheduler-cls "$package.decode_priority_scheduler.DecodePriorityScheduler" \
            --case "native_high:$main:$high" \
            --case "fence_high:$main:$high" --route-case fence_high:2 \
            --case "fifo_high:$main:$high" --dispatch-case fifo_high:1:2:1 \
            --case "native_near:$main:$near" \
            --case "fence_near:$main:$near" --route-case fence_near:2 \
            --case "native_high_after:$main:$high"
        ;;
    push|receive)
        if test "$variant" = push; then
            wiring=(--nixl-push)
            scheduler=DecodePriorityScheduler
            port=19940
        else
            wiring=()
            scheduler=ReceiveFencedDecodePriorityScheduler
            port=19960
        fi
        run "transport-$variant-b4096" 4096 "$port" "${wiring[@]}" \
            --d-scheduler-cls "$package.decode_priority_scheduler.$scheduler" \
            --case "native_high:$main:$high" \
            --case "fence_high:$main:$high" --route-case fence_high:2 \
            --case "native_near:$main:$near" \
            --case "fence_near:$main:$near" --route-case fence_near:2 \
            --case "native_high_after:$main:$high"
        ;;
    *) printf 'Unknown study variant: %s\n' "$variant" >&2; exit 2 ;;
esac
