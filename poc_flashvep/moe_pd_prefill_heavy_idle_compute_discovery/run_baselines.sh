#!/usr/bin/env bash
set -euo pipefail

runs=${1:?Provide the MoE run root}
prior=${2:?Provide the previous H200 resource experiment root}
runtime=${3:?Provide the pinned Python environment}
devices=${4:-5,6}
python="$runtime/bin/python"
study=poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.study
lease=poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch
export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"

readarray -t rate < <("$python" - "$runs/plan.json" <<'PY'
import json, sys
document = json.load(open(sys.argv[1]))
rates = {c['label']:c['qps'] for c in document['sweep']}
for label in ('p16k_90pct','p16k_125pct','natural_80pct'):
    print(rates[label])
PY
)

one() {
    local name=$1 layout=$2 budget=$3 cache=$4
    shift 4
    local folder="$runs/$name"
    if "$python" -m "$lease" --run-dir "$folder" --devices "$devices" --wall-seconds 950 -- \
        "$python" -m "$study" --layout "$layout" --model "$prior/models/qwen3-30b-a3b" \
        --out "$folder/online" --batch-tokens "$budget" --cache-gib "$cache" --layout-audit \
        --case "matched_near:$runs/frozen/16384x16-n64.json:${rate[0]}" \
        --case "matched_high:$runs/frozen/16384x16-n64.json:${rate[1]}" \
        --case "matched_natural:$runs/frozen/longx16-n24.json:${rate[2]}" "$@"; then
        printf '%s COMPLETE\n' "$name"
    else
        printf '%s TERMINATED, retained debug evidence\n' "$name"
    fi
}

one b0-dp2-practical dp2 2048 64
one b0-dp2-budget8192 dp2 8192 64
one b0-dp2-controlled dp2 2048 48
one b1-ep2-practical ep2 8192 84
one b1-ep2-controlled ep2 8192 48
if test -d "$prior/deepep_c_build/overlay"; then
    PYTHONPATH="$prior/deepep_c_build/overlay${PYTHONPATH:+:$PYTHONPATH}" \
        one b1-ep2-deepep ep2 8192 84 --all2all-backend deepep_high_throughput
fi
one b2-tp2-practical tp2 8192 84
one b2-tp2-controlled tp2 8192 24
one b4-token-suffix pd 16384 48 --d-batch-tokens 1024 --prefix-fraction .75
one b5-deflection pd 16384 48 --d-batch-tokens 512 --deflect-at 2
