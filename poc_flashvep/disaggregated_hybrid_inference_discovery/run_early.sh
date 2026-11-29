#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash path/to/run_early.sh smoke|confirm|quality|apc-fifo|apc-adaptive NEW_EPOCH_NAME" >&2
    exit 2
fi
server_root=${HYBRID_SERVER_ROOT:-$(realpath ..)}
storage=${HYBRID_RUN_ROOT:-"$server_root/h200_hybrid_runs"}
runtime=${HYBRID_RUNTIME_ROOT:-"$server_root/mllm_epd_runtime_env"}
prior=${HYBRID_DENSE_ROOT:-"$server_root/h200_resource_pd_runs"}
corpus="$prior/frozen"
target="$prior/models/qwen3-8b"
draft="$storage/model-assets/qwen3-0.6b"
out="$storage/$2"
export PATH="$runtime/bin:$PATH" CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"
export VLLM_USE_V2_MODEL_RUNNER=0
py="$runtime/bin/python"
options=()
if [[ "$1" == smoke ]]; then
    cases=(--case "cap_control_short:$corpus/16384x16-n24.json:1.85" --cap-control cap_control_short
           --case "early_cap_short:$corpus/16384x16-n24.json:1.85" --early-case early_cap_short --cap-control early_cap_short
           --case "early_cap_long:$corpus/16384x128-n24.json:1.85" --early-case early_cap_long --cap-control early_cap_long)
elif [[ "$1" == confirm ]]; then
    cases=(--case "cap_control_short:$corpus/16384x16-n128.json:1.85" --cap-control cap_control_short
           --case "early_cap_short:$corpus/16384x16-n128.json:1.85" --early-case early_cap_short --cap-control early_cap_short
           --case "cap_control_4k:$corpus/4096x16-n128.json:5.5" --cap-control cap_control_4k
           --case "early_cap_4k:$corpus/4096x16-n128.json:5.5" --early-case early_cap_4k --cap-control early_cap_4k
           --case "fifo_short:$corpus/16384x16-n128.json:1.85" --fifo-case fifo_short
           --case "fifo_medium:$corpus/16384x64-n128.json:1.85" --fifo-case fifo_medium
           --case "adaptive_medium:$corpus/16384x64-n128.json:1.85" --adaptive-case adaptive_medium
           --case "cap_control_long:$corpus/16384x128-n128.json:1.85" --cap-control cap_control_long
           --case "early_cap_long:$corpus/16384x128-n128.json:1.85" --early-case early_cap_long --cap-control early_cap_long
           --case "fifo_long:$corpus/16384x128-n128.json:1.85" --fifo-case fifo_long
           --case "adaptive_long:$corpus/16384x128-n128.json:1.85" --adaptive-case adaptive_long
           --case "fifo_natural:$corpus/natural-n128.json:2.3" --fifo-case fifo_natural --natural-case fifo_natural
           --case "adaptive_natural:$corpus/natural-n128.json:2.3" --adaptive-case adaptive_natural --natural-case adaptive_natural)
elif [[ "$1" == quality ]]; then
    trace="$storage/verbatim-n64.json"
    cases=(--case "cap_control_verbatim:$trace:2.0" --cap-control cap_control_verbatim --natural-case cap_control_verbatim
           --case "early_verbatim:$trace:2.0" --early-case early_verbatim --cap-control early_verbatim --natural-case early_verbatim
           --case "fifo_verbatim:$trace:2.0" --fifo-case fifo_verbatim --natural-case fifo_verbatim
           --case "adaptive_verbatim:$trace:2.0" --adaptive-case adaptive_verbatim --natural-case adaptive_verbatim)
elif [[ "$1" == apc-fifo || "$1" == apc-adaptive ]]; then
    options=(--apc)
    trace="$corpus/16384x64-n128.json"
    if [[ "$1" == apc-fifo ]]; then
        cases=(--case "fifo_medium_apc:$trace:1.85" --fifo-case fifo_medium_apc)
    else
        cases=(--case "adaptive_medium_apc:$trace:1.85" --adaptive-case adaptive_medium_apc)
    fi
else
    echo "Unknown experimental mode: $1" >&2
    exit 2
fi

"$py" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$out" --devices 5,6 --wall-seconds 4800 -- \
    taskset --cpu-list 33,35,37,39 "$py" -m poc_flashvep.disaggregated_hybrid_inference_discovery.native_pd \
    --model "$target" --out "$out/result" --port 28741 --cross-layer-blocks --early-draft "$draft" \
    --draft-tokens 4 --latency-only "${options[@]}" "${cases[@]}"
