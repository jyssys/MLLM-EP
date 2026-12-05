#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 ]]; then
    printf 'Usage: %s GPU_IDS LAYOUT PORT OUTPUT spec-first|sync-first|append-first|append-last\n' "$0" >&2
    exit 2
fi

pdv_gpus=$1
pdv_layout=$2
pdv_port=$3
pdv_out=$4
pdv_order=$5
pdv_module=poc_flashvep.pdv_feedback_aware_placement
mkdir -p "$pdv_out"

"$PDV_NATIVE_PY" -B -m "$pdv_module.launch" --gpus "$pdv_gpus" --layout "$pdv_layout" --port "$pdv_port" \
    --model "$PDV_LLEMMA_G" --prm "$PDV_LLEMMA_V" --out "$pdv_out/server" \
    --verifier llama --context 4096 --v-kv 2 --v-seqs 16 --v-enforce-eager >"$pdv_out/controller.log" 2>&1 &
pdv_controller=$!

pdv_close() {
    kill -TERM "$pdv_controller" 2>/dev/null || true
    wait "$pdv_controller" 2>/dev/null || true
}
trap pdv_close EXIT

for pdv_tick in $(seq 1 450); do
    if [[ -s "$pdv_out/server/ready.json" ]]; then break; fi
    kill -0 "$pdv_controller"
    sleep 1
done
test -s "$pdv_out/server/ready.json"

pdv_spex_warm=1
case "$pdv_order" in
    spec-first) pdv_arms=(spec sync) ;;
    sync-first) pdv_arms=(sync spec) ;;
    append-first) pdv_arms=(spec_append spec sync); pdv_spex_warm=8 ;;
    append-last) pdv_arms=(sync spec spec_append); pdv_spex_warm=8 ;;
    *) printf 'Unknown SPEX arm order: %s\n' "$pdv_order" >&2; exit 2 ;;
esac

for pdv_arm in "${pdv_arms[@]}"; do
    pdv_flags=()
    if [[ "$pdv_arm" != sync ]]; then pdv_flags+=(--speculative); fi
    if [[ "$pdv_arm" == spec_append ]]; then pdv_flags+=(--append-max-active 16); fi
    if ! env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOTAL_PARALLEL_BUDGET=24 \
       PYTHONPATH="$PDV_SPEX_FORK/python" "$PDV_SPEX_PY" -B -m "$pdv_module.spex_native" \
       --source "$PDV_SPEX_SOURCE" --ready "$pdv_out/server/ready.json" \
       --manifest "$PDV_MATH_MANIFEST" --trace "$pdv_out/$pdv_arm/trace" \
       --out "$pdv_out/$pdv_arm.json.gz" --qps .65 --count 32 --warm-count "$pdv_spex_warm" \
       "${pdv_flags[@]}" >"$pdv_out/$pdv_arm.log" 2>&1; then
        printf '%s adapter failed. Read %s/%s.log.\n' "$pdv_arm" "$pdv_out" "$pdv_arm"
    fi
done
