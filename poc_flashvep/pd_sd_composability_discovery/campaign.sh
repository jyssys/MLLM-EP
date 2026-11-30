#!/usr/bin/env bash
set -uo pipefail

phase=${1:?Use calibration, primary, or generality}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_composability_runs"}
frozen="${PDSD_INPUT_ROOT:-"$server/h200_resource_pd_runs"}/frozen"
study=poc_flashvep/pd_sd_composability_discovery
new="$root/workloads"
runner="$study/run.sh"

serve() {
    local epoch=$1
    if [[ -f "$root/$epoch/state/complete.json" ]]; then return 0; fi
    if [[ -e "$root/$epoch/state/failure.json" ]]; then return 1; fi
    bash "$runner" "$@" > "$root/$epoch.launch.log" 2>&1
}

cache_for() {
    local method=$1
    awk -v method="$method" '$1 == method {print $2, $3; found=1} END {if (!found) print "48 0"}' "$root/factorial_cache_gib.tsv"
}

passed_smoke() {
    local epoch=$1
    [[ -f "$root/$epoch/state/complete.json" ]] || return 1
    python - "$root/$epoch/result/smoke/requests.jsonl" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
if not path.exists():
    sys.exit(1)
records = [json.loads(line) for line in path.read_text().splitlines()]
sys.exit(not (len(records) == 8 and all(row["status"] == "OK" and
                                      len(row["tokens"]) == row["expected_output"] for row in records)))
PY
}

if [[ "$phase" == calibration ]]; then
    p_cases=(--limit 64 --case "sat4:$frozen/4096x128-n64.json:25" --case "sat16:$frozen/16384x128-n64.json:8")
    d_cases=(--decode-burst 1 8 16 32 --limit 64 --case "burst4:$frozen/4096x128-n64.json:1"
             --case "burst16:$frozen/16384x128-n64.json:1")
    tuning=(--limit 32 --natural-case tune --case "tune:$new/gsm8k-calibration-n32.json:4.0")
    for method in ar eagle3 dflash; do
        serve "dense-prefill-$method-calibration" 6 dense prefill "$method" "${p_cases[@]}"
        serve "dense-pd-$method-bursts" 5,6 dense pd "$method" "${d_cases[@]}"
        serve "dense-dp-$method-calibration" 5,6 dense dp "$method" "${p_cases[@]}"
    done
    for budget in 3 5; do
        for arch in pd dp; do
            serve "dense-$arch-eagle3-k$budget" 5,6 dense "$arch" eagle3 --draft-tokens "$budget" "${tuning[@]}"
        done
    done
    python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root"
    exit $?
fi

if [[ "$phase" == decode-resident ]]; then
    for method in ar eagle3 dflash; do
        serve "dense-pd-$method-bursts-b16" 5,6 dense pd "$method" --limit 64 --decode-burst 16 \
            --case "burst16:$frozen/16384x128-n64.json:1"
    done
    exit 0
fi

if [[ "$phase" == standalone-profile ]]; then
    for method in ar eagle3 dflash; do
        serve "dense-prefill-$method-standalone-profile" 6 dense prefill "$method" --observe --poll-gpu --limit 48 \
            --max-seqs 1 --case "cal4:$frozen/4096x128-n64.json:3" --case "cal16:$frozen/16384x128-n64.json:1.10"
    done
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    for method in ar eagle3 dflash; do
        read -r gib blocks < <(cache_for "$method")
        extra=(--cache-gib "$gib" --target-blocks "$blocks")
        if [[ "$method" == eagle3 ]]; then extra+=(--draft-tokens "$budget"); fi
        serve "dense-pd-$method-low-observe" 5,6 dense pd "$method" "${extra[@]}" --observe --poll-gpu --limit 48 \
            --case "l16-o128-low-probe:$frozen/16384x128-n64.json:1.30"
    done
    exit 0
fi

if [[ "$phase" == capacity-intervention ]]; then
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    bash "$0" dflash-target-budget
    bash "$0" moe-eagle-calibration
    if [[ -f "$root/moe-pd-dflash-generalize/state/complete.json" ]] &&
       near=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root" --moe-near); then
        for method in ar eagle3; do
            serve "moe-pd-$method-unpacked" 5,6 moe pd "$method" --unpacked \
                --case "l16-o128-medium:$frozen/16384x128-n128.json:1.85" \
                --case "l16-o128-moe-near:$frozen/16384x128-n128.json:$near"
        done
    fi
    case4=(--case "l16-o128-scale:$frozen/16384x128-n128.json:3.70")
    for arm in pd2/ar pd3/ar dp4/ar dp4/eagle3 pd3/eagle3 pd2/eagle3 pd2/dflash pd3/dflash dp4/dflash; do
        placement=${arm%/*}
        method=${arm#*/}
        read -r gib blocks < <(cache_for "$method")
        extra=(--cache-gib "$gib" --target-blocks "$blocks")
        if [[ "$method" == eagle3 ]]; then extra+=(--draft-tokens "$budget"); fi
        case "$placement" in
            dp4) arch=dp; workers=(--replicas 4) ;;
            pd2) arch=pd; workers=(--prefill-workers 2 --decode-workers 2) ;;
            pd3) arch=pd; workers=(--prefill-workers 3 --decode-workers 1) ;;
        esac
        serve "dense-$arch-$method-capacity-$placement" 4,5,6,7 dense "$arch" "$method" \
            "${extra[@]}" "${workers[@]}" "${case4[@]}"
    done
    exit 0
fi

if [[ "$phase" == dflash-target-budget ]]; then
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    read -r gib blocks < <(cache_for dflash)
    cases=(--case "l16-o128-medium:$frozen/16384x128-n128.json:1.85"
           --case "l4-o256-medium:$frozen/4096x256-n128.json:$middle")
    # Dense block 16 reserves 14 additional slots per sequence in the pinned runtime.
    equal_target=(--cache-gib "$gib" --target-blocks "$blocks" --batch-tokens 9984)
    serve dense-pd-dflash-budget-match 5,6 dense pd dflash "${equal_target[@]}" \
        --independent-d-batch-tokens 8192 "${cases[@]}"
    serve dense-dp-dflash-budget-match 5,6 dense dp dflash "${equal_target[@]}" "${cases[@]}"
    serve dense-pd-dflash-budget-contextonly 5,6 dense pd dflash "${equal_target[@]}" \
        --independent-d-batch-tokens 8192 --omit-p-dflash-query "${cases[@]}"
    exit 0
fi

if [[ "$phase" == dflash-budget-long ]]; then
    read -r gib blocks < <(cache_for dflash)
    serve dense-pd-dflash-budget-long 5,6 dense pd dflash --cache-gib "$gib" --target-blocks "$blocks" \
        --batch-tokens 9984 --independent-d-batch-tokens 8192 --limit 512 \
        --case "long:$new/16384x128-n512.json:1.85"
    exit 0
fi

if [[ "$phase" == moe-eagle-calibration ]]; then
    near=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root" --moe-near) || exit 1
    for budget in 1 3; do
        for arch in dp pd; do
            serve "moe-$arch-eagle3-k$budget-calibration" 5,6 moe "$arch" eagle3 --draft-tokens "$budget" \
                --limit 24 --case "tune16:$new/practical-16384x128-n24.json:$near"
        done
    done
    budget=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root" --moe-eagle) || exit 1
    if [[ "$budget" == 1 ]]; then
        for arch in dp pd; do
            serve "moe-$arch-eagle3-k1-matched" 5,6 moe "$arch" eagle3 --draft-tokens 1 \
                --case "l16-o128-medium:$frozen/16384x128-n128.json:1.85" \
                --case "l16-o128-moe-near:$frozen/16384x128-n128.json:$near"
        done
    fi
    exit 0
fi

if [[ "$phase" == primary || "$phase" == grid ]]; then
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    cases=(
        --case "l16-o128-medium:$frozen/16384x128-n128.json:1.85"
        --case "l16-o16-medium:$frozen/16384x16-n128.json:1.85"
        --case "l16-o16-high:$frozen/16384x16-n128.json:2.60"
        --case "l4-o128-medium:$frozen/4096x128-n128.json:$middle"
        --case "l4-o128-upper:$frozen/4096x128-n128.json:$upper"
        --case "l4-o256-medium:$frozen/4096x256-n128.json:$middle"
    )
    suffix=main
    if [[ "$phase" == grid ]]; then
        if [[ -s "$root/runtime-candidates/sglang/toolkit-path.txt" ]]; then
            bash "$study/sglang_campaign.sh" smoke > "$root/sglang-smoke-cuda130.log" 2>&1
        fi
        read -r gib blocks < <(cache_for dflash)
        serve dense-pd-dflash-contextonly 5,6 dense pd dflash --cache-gib "$gib" --target-blocks "$blocks" \
            --omit-p-dflash-query "${cases[@]:0:2}" "${cases[@]:10:2}"
        suffix=grid
        cases=(
            --case "l16-o128-low:$frozen/16384x128-n128.json:0.80"
            --case "l16-o128-high:$frozen/16384x128-n128.json:2.60"
            --case "l16-o64-medium:$frozen/16384x64-n128.json:1.85"
            --case "l4-o512-medium:$new/4096x512-n128.json:$middle"
            --case "l4-o128-constant:$frozen/4096x128-n128.json:1.85"
            --case "l8-o128-constant:$frozen/8192x128-n128.json:1.85"
            --case "l1-o128-constant:$new/1024x128-n128.json:1.85"
            --case "l32-o128-constant:$frozen/32768x128-n128.json:0.80"
        )
    fi
    for arm in pd/ar dp/ar dp/eagle3 pd/eagle3 pd/dflash dp/dflash; do
        arch=${arm%/*}
        method=${arm#*/}
        read -r gib blocks < <(cache_for "$method")
        extra=(--cache-gib "$gib" --target-blocks "$blocks")
        if [[ "$method" == eagle3 ]]; then extra+=(--draft-tokens "$budget"); fi
        serve "dense-$arch-$method-$suffix" 5,6 dense "$arch" "$method" "${extra[@]}" "${cases[@]}"
    done
    exit 0
fi

if [[ "$phase" == generality ]]; then
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    bash "$study/sglang_campaign.sh" smoke > "$root/sglang-smoke-toolchain.log" 2>&1
    natural=(
        --natural-case longbench --case "longbench:$new/longbench-natural-n64.json:1.1"
        --natural-case summarization --case "summarization:$new/govreport-natural-n32.json:1.1"
        --natural-case reasoning --case "reasoning:$new/gsm8k-natural-n64.json:4"
        --natural-case code --case "code:$new/humaneval-natural-n32.json:4"
    )
    for arm in dp/dflash pd/dflash pd/eagle3 dp/eagle3 dp/ar pd/ar; do
        arch=${arm%/*}
        method=${arm#*/}
        read -r gib blocks < <(cache_for "$method")
        extra=(--cache-gib "$gib" --target-blocks "$blocks")
        if [[ "$method" == eagle3 ]]; then extra+=(--draft-tokens "$budget"); fi
        serve "dense-$arch-$method-natural" 5,6 dense "$arch" "$method" "${extra[@]}" "${natural[@]}"
    done
    exit 0
fi

if [[ "$phase" == attribution || "$phase" == intervention || "$phase" == confirmation || "$phase" == practical ||
      "$phase" == apc || "$phase" == long-confirm || "$phase" == relative || "$phase" == backend ]]; then
    read -r middle upper budget < "$root/factorial_contract.txt" || exit 1
    primary=(--case "l16-o128-medium:$frozen/16384x128-n128.json:1.85"
             --case "l4-o256-medium:$frozen/4096x256-n128.json:$middle")
    get_control() {
        read -r gib blocks < <(cache_for "$1")
        extra=(--cache-gib "$gib" --target-blocks "$blocks")
        if [[ "$1" == eagle3 ]]; then extra+=(--draft-tokens "$budget"); fi
    }
    if [[ "$phase" == attribution ]]; then
        for arm in pd/ar pd/eagle3 pd/dflash dp/ar dp/eagle3 dp/dflash; do
            arch=${arm%/*}
            method=${arm#*/}
            get_control "$method"
            epoch="dense-$arch-$method-observe"
            if [[ -e "$root/$epoch/state/failure.json" ]]; then epoch="dense-$arch-$method-retry-observe"; fi
            serve "$epoch" 5,6 dense "$arch" "$method" "${extra[@]}" --limit 32 --observe --poll-gpu "${primary[@]}"
        done
        get_control dflash
        activity=("${primary[@]:0:2}" --kernel-activity "${PDSD_INPUT_ROOT:-"$server/h200_resource_pd_runs"}/libpd_kernel_activity.so")
        epoch=dense-pd-dflash-kernels
        if [[ -e "$root/$epoch/state/failure.json" ]]; then epoch=dense-pd-dflash-retry-kernels; fi
        serve "$epoch" 5,6 dense pd dflash "${extra[@]}" --limit 24 --observe "${activity[@]}"
    elif [[ "$phase" == intervention ]]; then
        bash "$0" attribution
        bash "$study/sglang_campaign.sh" smoke > "$root/sglang-smoke.log" 2>&1
        for method in ar eagle3 dflash; do
            get_control "$method"
            serve "dense-pd-$method-unpacked" 5,6 dense pd "$method" "${extra[@]}" --unpacked "${primary[@]}"
        done
        get_control eagle3
        serve dense-pd-eagle3-prefillk1 5,6 dense pd eagle3 "${extra[@]}" --prefill-budget 1 "${primary[@]}"
    elif [[ "$phase" == confirmation ]]; then
        bash "$study/sglang_campaign.sh" smoke > "$root/sglang-smoke-recovery.log" 2>&1
        for round in 2 3; do
            if [[ "$round" == 2 ]]; then order=(dp/dflash pd/dflash pd/eagle3 dp/eagle3 dp/ar pd/ar)
            else order=(pd/eagle3 dp/eagle3 dp/ar pd/ar pd/dflash dp/dflash)
            fi
            for arm in "${order[@]}"; do
                arch=${arm%/*}
                method=${arm#*/}
                get_control "$method"
                serve "dense-$arch-$method-confirm$round" 5,6 dense "$arch" "$method" "${extra[@]}" "${primary[@]}"
            done
        done
    else
        for arm in dp/ar pd/ar pd/dflash dp/dflash dp/eagle3 pd/eagle3; do
            arch=${arm%/*}
            method=${arm#*/}
            get_control "$method"
            case "$phase" in
                practical)
                    extra=()
                    if [[ "$method" == eagle3 ]]; then extra=(--draft-tokens "$budget"); fi
                    tune=(--limit 24 --case "tune4:$new/practical-4096x256-n24.json:$middle"
                          --case "tune16:$new/practical-16384x128-n24.json:1.85")
                    for tokens in 4096 8192 16384; do
                        serve "dense-$arch-$method-b$tokens-practical-calibration" 5,6 dense "$arch" "$method" \
                            "${extra[@]}" --gpu-memory-utilization .90 --batch-tokens "$tokens" "${tune[@]}"
                    done
                    tokens=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root" --practical "$arch" "$method")
                    controls=(--gpu-memory-utilization .90 --batch-tokens "$tokens" "${primary[@]}")
                    ;;
                apc)
                    hotset=(--limit 64 --case "prefix-hot:$new/16384x128-hotset-n64.json:1.85")
                    serve "dense-$arch-$method-apc-off" 5,6 dense "$arch" "$method" "${extra[@]}" "${hotset[@]}"
                    controls=(--apc "${hotset[@]}"
                              --case "prefix-first:$frozen/16384x128-n64.json:1.85"
                              --case "prefix-replay:$frozen/16384x128-n64.json:1.85")
                    ;;
                long-confirm) controls=(--limit 512 --case "long:$new/16384x128-n512.json:1.85") ;;
                backend)
                    controls=(--attention FLASHINFER --limit 64 "${primary[@]:0:2}")
                    if [[ "$method" != ar ]]; then controls+=(--draft-attention FLASH_ATTN); fi
                    ;;
                relative)
                    selection=(--root "$root" --relative "$arch" "$method")
                    if ! rate=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration "${selection[@]}"); then continue; fi
                    controls=(--case "relative4:$frozen/4096x128-n128.json:$rate")
                    ;;
            esac
            serve "dense-$arch-$method-$phase" 5,6 dense "$arch" "$method" "${extra[@]}" "${controls[@]}"
        done
        if [[ "$phase" == long-confirm ]]; then
            get_control dflash
            serve dense-pd-dflash-contextonly-long 5,6 dense pd dflash "${extra[@]}" --omit-p-dflash-query \
                --limit 512 --case "long:$new/16384x128-n512.json:1.85"
        fi
    fi
    exit 0
fi

if [[ "$phase" == moe ]]; then
    bash "$study/sglang_campaign.sh" smoke > "$root/sglang-smoke-router.log" 2>&1
    for arm in pd/eagle3 pd/dflash dp/dflash dp/eagle3; do
        arch=${arm%/*}
        method=${arm#*/}
        serve "moe-$arch-$method-smoke" 5,6 moe "$arch" "$method" --limit 8 --case "smoke:$frozen/4096x128-n64.json:3"
        if [[ "$arch/$method" == pd/dflash ]] && ! passed_smoke moe-pd-dflash-smoke; then
            serve moe-pd-dflash-unpacked-smoke 5,6 moe pd dflash --unpacked --limit 8 --case "smoke:$frozen/4096x128-n64.json:3"
        fi
    done
    cases=(--case "l16-o128-medium:$frozen/16384x128-n128.json:1.85"
           --case "l4-o128-medium:$frozen/4096x128-n128.json:6" --case "l4-o256-medium:$frozen/4096x256-n128.json:6")
    for method in ar eagle3 dflash; do
        if [[ "$method" == ar ]] || passed_smoke "moe-dp-$method-smoke"; then
            serve "moe-prefill-$method-calibration" 6 moe prefill "$method" --limit 64 \
                --case "sat16:$frozen/16384x128-n64.json:8"
        fi
    done
    if near=$(python -m poc_flashvep.pd_sd_composability_discovery.calibration --root "$root" --moe-near); then
        cases+=(--case "l16-o128-moe-near:$frozen/16384x128-n128.json:$near")
    else
        echo "NOT_RUN MoE capacity-relative near-load cell after standalone AR calibration failed" >&2
    fi
    for arm in pd/ar dp/ar dp/eagle3 pd/eagle3 pd/dflash dp/dflash; do
        arch=${arm%/*}
        method=${arm#*/}
        extra=()
        if [[ "$method" != ar ]] && ! passed_smoke "moe-$arch-$method-smoke"; then
            if [[ "$arch/$method" == pd/dflash ]] && passed_smoke moe-pd-dflash-unpacked-smoke; then
                extra=(--unpacked)
            else
                echo "NOT_RUN MoE $arch $method online matrix after the native smoke failed" >&2
                continue
            fi
        fi
        serve "moe-$arch-$method-generalize" 5,6 moe "$arch" "$method" "${extra[@]}" "${cases[@]}"
    done
    exit 0
fi

echo "Unknown campaign phase $phase" >&2
exit 2
