#!/usr/bin/env bash
set -euo pipefail

folder=$(realpath -m "${1:?Specify the new epoch directory}")
prior=$(realpath "${2:?Specify the existing model runtime root}")
runtime=$(realpath "${3:?Specify the pinned Python prefix}")
prime=$(realpath "${4:?Specify the N24 priming trace}")
trace=$(realpath "${5:?Specify the paired test trace}")
port=${6:?Specify the first server port}
mode=${7:?Specify clean, lean, split, engine, or scheduler}
policy=${8:?Specify gate or fifo}
order=${9:?Specify ABA or BAB}
shift 9

export PATH="$runtime/bin:$PATH"
export CC="$runtime/bin/x86_64-conda-linux-gnu-gcc" CXX="$runtime/bin/x86_64-conda-linux-gnu-g++"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LIBRARY_PATH="$prior/linker-driver${LIBRARY_PATH:+:$LIBRARY_PATH}"

package=poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery
python="$runtime/bin/python"
diagnostic=()
case "$mode" in
    clean) ;;
    lean) diagnostic=(--latency-only) ;;
    split) diagnostic=(--latency-only --decode-io-cpus 41,43) ;;
    engine) diagnostic=(--d-engine-metrics) ;;
    scheduler) diagnostic=(--d-scheduler-cls "$package.decode_priority_scheduler.NativeTokenClockScheduler"
                           --d-token-clock "$folder/d_token_clock.jsonl") ;;
    *) printf 'Unknown observer mode: %s\n' "$mode" >&2; exit 2 ;;
esac

cases=()
test "$#" -ge 1
for item in "$@"; do
    rate=${item%%:*}
    contract=${item#*:}
    tag=${rate//./_}
    for n in 1 2 3; do
        arm=${order:n-1:1}
        turn="${arm,,}_${tag}_$n"
        cases+=(--case "$turn:$trace:$rate")
        if test "$contract" = natural; then
            cases+=(--natural-case "$turn")
        elif test "$contract" != fixed; then
            printf 'Unknown generation contract: %s\n' "$contract" >&2; exit 2
        fi
        if test "$arm" = B; then
            if test "$policy" = fifo; then
                cases+=(--dispatch-case "$turn:1:2:1")
            elif test "$policy" = gate; then
                cases+=(--gate-case "$turn:2:1")
            else
                printf 'Unknown routing method: %s\n' "$policy" >&2; exit 2
            fi
        elif test "$arm" != A; then
            printf 'Order must be ABA or BAB\n' >&2; exit 2
        fi
    done
    if test "$policy" = fifo; then
        cases+=(--case "credit_${tag}:$trace:$rate" --dispatch-case "credit_${tag}:1:0:1")
    else
        cases+=(--case "credit_${tag}:$trace:$rate" --gate-case "credit_${tag}:0:1")
    fi
    if test "$contract" = natural; then
        cases+=(--natural-case "credit_${tag}")
    fi
done

"$python" -m poc_flashvep.mllm_specific_disaggregation_discovery.gpu_epoch \
    --run-dir "$folder" --devices 5,6 --wall-seconds 2700 -- \
    "$python" -m "$package.study" --layout pd --model "$prior/models/qwen3-30b-a3b" \
    --out "$folder/online" --batch-tokens 16384 --d-batch-tokens 16384 --cache-gib 48 --port "$port" \
    --p-cpus 1,3,5,7,9,11,13,15 --d-cpus 17,19,21,23,25,27,29,31 --client-cpus 33,35,37,39 \
    --case "prime:$prime:3.215" "${diagnostic[@]}" "${cases[@]}"
