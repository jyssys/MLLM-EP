#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    printf 'Usage: %s GPU_ID FIRST_PORT OUTPUT default-first|eager-first\n' "$0" >&2
    exit 2
fi
: "${PDV_NATIVE_PY:?Set PDV_NATIVE_PY to the pinned Native environment}"
: "${PDV_G:?Set PDV_G to the pinned generator Snapshot}"
: "${PDV_V:?Set PDV_V to the pinned PRM Snapshot (not launched)}"
: "${PDV_MATH_MANIFEST:?Set PDV_MATH_MANIFEST to the measured workload manifest}"
: "${PDV_OLD_SOURCE:?Set PDV_OLD_SOURCE to an observed 3-GPU receipt}"
: "${PDV_NEW_SOURCE:?Set PDV_NEW_SOURCE to an observed 4-GPU receipt}"

pdv_gpu=$1
pdv_port=$2
pdv_out=$3
pdv_module=poc_flashvep.pdv_feedback_aware_placement
pdv_client_flags=()
case "$4" in
    default-first) pdv_modes=(default eager) ;;
    eager-first) pdv_modes=(eager default); pdv_client_flags=(--reverse-waves) ;;
    *) exit 2 ;;
esac
mkdir -- "$pdv_out"
pdv_exit=0
for pdv_mode in "${pdv_modes[@]}"; do
    (
        set -e
        pdv_arm=$pdv_out/$pdv_mode
        mkdir -- "$pdv_arm"
        pdv_flags=()
        if [[ "$pdv_mode" == eager ]]; then pdv_flags=(--gen-eager); fi
        "$PDV_NATIVE_PY" -B -m "$pdv_module.launch" --gpus "$pdv_gpu" --layout pd --port "$pdv_port" \
            --model "$PDV_G" --prm "$PDV_V" --out "$pdv_arm/server" --batch-invariant "${pdv_flags[@]}" \
            >"$pdv_arm/controller.log" 2>&1 &
        pdv_controller=$!
        pdv_close() {
            if jobs -pr | grep -Fxq -- "$pdv_controller"; then
                kill -TERM "$pdv_controller" 2>/dev/null || true
            fi
            wait "$pdv_controller" 2>/dev/null || true
        }
        trap pdv_close EXIT
        for pdv_tick in $(seq 1 430); do
            if [[ -s "$pdv_arm/server/ready.json" ]]; then break; fi
            kill -0 "$pdv_controller" || exit 1
            sleep 1
        done
        test -s "$pdv_arm/server/ready.json" || exit 1
        CUDA_VISIBLE_DEVICES= "$PDV_NATIVE_PY" -B -m "$pdv_module.bi_path_probe" \
            --ready "$pdv_arm/server/ready.json" --manifest "$PDV_MATH_MANIFEST" \
            --model "$PDV_G" --prm "$PDV_V" --old-source "$PDV_OLD_SOURCE" --new-source "$PDV_NEW_SOURCE" \
            --out "$pdv_arm/first_steps.json.gz" "${pdv_client_flags[@]}" >"$pdv_arm/probe.log" 2>&1
    ) || pdv_exit=1
    pdv_port=$((pdv_port + 32))
done
exit "$pdv_exit"
