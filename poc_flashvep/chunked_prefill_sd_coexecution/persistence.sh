#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Usage: persistence.sh phase-aware|phase-trace|short|long|logits|controls|natural|short-capacity}
server=${PDSD_SERVER_ROOT:-$(realpath ..)}
root=${PDSD_RUN_ROOT:-"$server/h200_chunked_sd_runs"}
frozen="$server/h200_resource_pd_runs/frozen"
study=poc_flashvep/chunked_prefill_sd_coexecution
export PDSD_SERVER_ROOT="$server" PDSD_RUN_ROOT="$root"

run() {
    bash "$study/campaign.sh" run "$@" || true
}

case "$phase" in
phase-aware)
    python="${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}/bin/python"
    "$python" - "$root" <<'PY' > "$root/phase-aware-selected.tsv"
from pathlib import Path
import sys
from poc_flashvep.chunked_prefill_sd_coexecution.analyze import online

arms, _ = online(Path(sys.argv[1]))
for method in ("ar", "eagle3", "dflash"):
    for case in ("long", "short"):
        eligible = [a for a in arms if a["epoch"].startswith("adaptive-") and a["status"] == "complete"
                    and a["name"] == case and a["method"] == method and a["n"] == 64
                    and a["mixed_cap"] is not None]
        if eligible:
            best = max(eligible, key=lambda a: (a["decode_fraction"] >= .95,
                                              a["goodput"] if a["decode_fraction"] >= .95 else a["decode_fraction"],
                                              -a["e2e_ms"]["p95"]))
            print(method, case, best["mixed_cap"], f"{best['decode_fraction']:.5f}", best["epoch"])
PY
    while read -r method workload cap fraction chosen; do
        if [[ "$workload" == long ]]; then
            cases=(--case "long:$frozen/16384x128-n128.json:1.85")
        else
            cases=(--case "short:$frozen/4096x256-n128.json:5.912")
        fi
        run "phaseaware-dense-dp-$method-c8192-mixed$cap-$workload" dense dp "$method" 8192 5,6 \
            --mixed-chunk-cap "$cap" "${cases[@]}"
    done < "$root/phase-aware-selected.tsv"
    "$python" - "$root" <<'PY' > "$root/phase-aware-promoted.tsv"
from pathlib import Path
import sys
from poc_flashvep.chunked_prefill_sd_coexecution.analyze import online

arms, _ = online(Path(sys.argv[1]))
for case in ("long", "short"):
    strong = [a for a in arms if a["n"] == 128 and a["name"] == case and a["mode"] == "pd"
              and a["epoch"].startswith(("reference-", "v2-")) and a["completed"] == 128
              and a["decode_fraction"] >= .95]
    trials = [a for a in arms if a["epoch"].startswith("phaseaware-") and a["method"] != "ar"
              and a["n"] == 128 and a["name"] == case and a["status"] == "complete"
              and a["completed"] == 128 and a["decode_fraction"] >= .95]
    if not strong:
        continue
    best_e2e, best_goodput = min(a["e2e_ms"]["p95"] for a in strong), max(a["goodput"] for a in strong)
    promising = [a for a in trials if a["e2e_ms"]["p95"] <= .9 * best_e2e or a["goodput"] >= 1.1 * best_goodput]
    if promising:
        cell = min(promising, key=lambda a: a["e2e_ms"]["p95"])
        print(cell["method"], case, cell["mixed_cap"])
PY
    while read -r method workload cap; do
        if [[ "$workload" == long ]]; then
            fixed=16384x128
            qps=1.85
        else
            fixed=4096x256
            qps=5.912
        fi
        for round in 2 3; do
            cases=(--case "$workload:$frozen/$fixed-n128.json:$qps")
            if [[ "$round" == 3 ]]; then
                cases+=(--limit 512 --case "${workload}512:$root/workloads/$workload-n512.json:$qps")
            fi
            run "phaseaware-dense-dp-$method-c8192-mixed$cap-$workload-r$round" dense dp "$method" 8192 5,6 \
                --mixed-chunk-cap "$cap" "${cases[@]}"
        done
    done < "$root/phase-aware-promoted.tsv"
    bash "$study/persistence.sh" phase-trace
    ;;
phase-trace)
    cases=(--limit 40 --observe --poll-gpu --mixed-chunk-cap 128
           --case "long:$frozen/16384x128-n128.json:1.85")
    for method in ar eagle3 dflash; do
        extras=()
        if [[ "$method" == ar ]]; then
            extras=(--case "shorter-decode:$root/workloads/long-out64.json:1.85")
        fi
        run "phase-trace-dense-dp-$method-c8192-mixed128" dense dp "$method" 8192 5,6 \
            "${cases[@]}" "${extras[@]}"
    done
    ;;
controls)
    cases=(--limit 64 --case "long:$frozen/16384x128-n128.json:1.85"
           --case "short:$frozen/4096x256-n128.json:5.912")
    for method in ar eagle3 dflash; do
        for cap in 128 256 512 1024; do
            prior="adaptive-dense-dp-$method-c8192-mixed$cap"
            if [[ -f "$root/$prior/state/failure.json" ]]; then
                run "$prior-retry" dense dp "$method" 8192 5,6 \
                    --mixed-chunk-cap "$cap" "${cases[@]}"
            fi
        done
    done
    ;;
short)
    python="${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}/bin/python"
    while read -r method; do
        run "phase-light-dense-dp-$method-c8192-mixed128" dense dp "$method" 8192 5,6 \
            --mixed-chunk-cap 128 --observe --engine-only --limit 40 \
            --case "long:$frozen/16384x128-n128.json:1.85"
    done < <("$python" - "$root" <<'PY'
from pathlib import Path
import sys
from poc_flashvep.chunked_prefill_sd_coexecution.analyze import online, observations

root = Path(sys.argv[1])
records, _ = online(root)
phase = [r for r in records if r["epoch"].startswith("phase-trace-") and r["name"].startswith("long_")]
for obs in observations(root, phase):
    if obs["method"] in ("ar", "eagle3") and obs["evidence"] != "TRACE_ANALYSIS":
        print(obs["method"])
PY
    )
    for round in 2 3; do
        methods=(ar eagle3 dflash)
        if [[ "$round" == 2 ]]; then methods=(eagle3 dflash ar); fi
        cases=(--case "short:$frozen/4096x256-n128.json:5.912")
        if [[ "$round" == 3 ]]; then
            cases+=(--limit 512 --case "short512:$root/workloads/short-n512.json:5.912")
        fi
        if [[ "$round" == 2 ]]; then
            run "confirm-dense-pd-dflash-c8192-contextonly-r$round" dense pd dflash 8192 5,6 \
                --independent-d-batch-tokens 8192 --omit-p-dflash-query "${cases[@]}"
        fi
        for method in "${methods[@]}"; do
            run "confirm-dense-dp-$method-c256-r$round" dense dp "$method" 256 5,6 "${cases[@]}"
        done
        if [[ "$round" == 3 ]]; then
            run "confirm-dense-pd-dflash-c8192-contextonly-r$round" dense pd dflash 8192 5,6 \
                --independent-d-batch-tokens 8192 --omit-p-dflash-query "${cases[@]}"
        fi
    done
    ;;
long)
    cases=(--limit 512 --case "long512:$root/workloads/long-n512.json:1.85")
    run confirm-dense-dp-dflash-c256-contextonly-long512 dense dp dflash 256 5,6 \
        --skip-unused-dflash-queries --case "long:$frozen/16384x128-n128.json:1.85" "${cases[@]}"
    run confirm-dense-dp-dflash-c256-native-long512 dense dp dflash 256 5,6 \
        --case "long:$frozen/16384x128-n128.json:1.85" "${cases[@]}"
    run confirm-dense-pd-dflash-c8192-contextonly-long512 dense pd dflash 8192 5,6 \
        --independent-d-batch-tokens 8192 --omit-p-dflash-query "${cases[@]}"
    ;;
short-capacity)
    cases=()
    for rate in 11.824 14.780 17.736; do
        cases+=(--case "short-$rate:$frozen/4096x256-n128.json:$rate")
    done
    for method in ar eagle3 dflash; do
        run "ladder-edge-dense-dp-$method-c256-short" dense dp "$method" 256 5,6 "${cases[@]}"
    done
    run ladder-edge-dense-pd-dflash-c8192-contextonly dense pd dflash 8192 5,6 \
        --independent-d-batch-tokens 8192 --omit-p-dflash-query "${cases[@]}"
    ;;
logits)
    python="${PDSD_RUNTIME:-"$server/mllm_epd_runtime_env"}/bin/python"
    for method in eagle3 dflash; do
        width=4
        if [[ "$method" == dflash ]]; then width=16; fi
        replay="$root/workloads/divergence-$method.json"
        if [[ ! -f "$replay" ]]; then
            "$python" -m poc_flashvep.chunked_prefill_sd_coexecution.divergence \
                --reference "$root/matched-dense-dp-ar-c256-short/result/short/requests.jsonl" \
                --trial "$root/matched-dense-dp-$method-c256-short/result/short/requests.jsonl" \
                --source "$frozen/4096x256-n128.json" --out "$replay" --width "$width"
        fi
        bash "$study/run_physical.sh" "physical-dense-$method-logits" dense "$method" \
            --contexts 4096 --prefill 256 --batches 1 4 --repeats 2 --divergence "$replay" || true
    done
    ;;
natural)
    if [[ ! -f "$root/phase-aware-promoted.tsv" ]]; then exit 0; fi
    while read -r method workload cap; do
        run "dense-dp-$method-mixed$cap-natural" dense dp "$method" 8192 5,6 --mixed-chunk-cap "$cap" \
            --case "longbench:$root/workloads/longbench-natural-n64.json:1.10" --natural-case longbench \
            --case "summarization:$root/workloads/govreport-natural-n32.json:1.10" --natural-case summarization \
            --case "reasoning:$root/workloads/gsm8k-natural-n64.json:4" --natural-case reasoning \
            --case "code:$root/workloads/humaneval-natural-n32.json:4" --natural-case code \
            --case "sharegpt:$root/workloads/sharegpt-natural.json:4" --natural-case sharegpt
    done < "$root/phase-aware-promoted.tsv"
    ;;
*)
    exit 2
    ;;
esac
