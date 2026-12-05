#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    printf 'Usage: %s RAW_EXECUTION_ROOT NEW_EVIDENCE_ROOT\n' "$0" >&2
    exit 2
fi
: "${PDV_PY:?Set PDV_PY to the pinned native Python}"
: "${PDV_PLOT_PY:?Set PDV_PLOT_PY to a Python with matplotlib and numpy}"

pdv_run_root=$1
pdv_export=$2
pdv_module=poc_flashvep.pdv_feedback_aware_placement
pdv_tables=$pdv_export/tables
mkdir -- "$pdv_export"

pdv() {
    "$PDV_PY" -B -m "$pdv_module.$1" "${@:2}"
}

pdv summarize --root "$pdv_run_root" --out "$pdv_tables"
pdv optimizer --runs "$pdv_tables/runs.json" --out "$pdv_tables/optimizer.json"
pdv model_validation --optimizer "$pdv_tables/optimizer.json" --out "$pdv_tables/optimizer_summary.json"
pdv compare --runs "$pdv_tables/runs.json" --out "$pdv_tables/placements.json"
pdv interventions --runs "$pdv_tables/runs.json" --out "$pdv_tables/interventions.json"
pdv dag_sim --root "$pdv_run_root" --out "$pdv_tables/dag_simulation.json"
pdv native_counters --runs "$pdv_tables/runs.json" --out "$pdv_tables/native_counters.json"
pdv spex_results --root "$pdv_run_root" --out "$pdv_tables/spex_results.json"
pdv priority_results --root "$pdv_run_root" --out "$pdv_tables/priority_results.json"
pdv paired --root "$pdv_run_root" --out "$pdv_tables/paired_held.json"
pdv paired --root "$pdv_run_root" --pattern 'followup3_*/*/beam_low.json.gz' --out "$pdv_tables/paired_low.json"
pdv paired --root "$pdv_run_root" --pattern 'floor3_*/*/beam_floor.json.gz' --out "$pdv_tables/paired_floor.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_warm8/*/beam_q5.json.gz' --out "$pdv_tables/paired_8gpu_q5.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_warm8/*/beam_q25.json.gz' --out "$pdv_tables/paired_8gpu_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_warm4_*/*/beam_q065.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_warm4_*/*/beam_q25.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_confirm4*/*/beam_q065.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_confirm_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_confirm4*/*/beam_q25.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_confirm_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_invariant4_*/*/beam_q065.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_invariant_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'scale_invariant4_*/*/beam_q125.json.gz' --gpu-block --out "$pdv_tables/paired_4gpu_invariant_q125.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_deploy4_*/*/beam_q065.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_deploy4_*/*/beam_q25.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_deploy4_*/*/beam_w4_q065.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_w4_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_matchedkv4_*/*/beam_q10.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_equal_kv_q10.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_matchedkv4_*/*/beam_q25.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_equal_kv_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'llama_matchedkv4_*/*/beam_w4_q10.json.gz' --gpu-block --out "$pdv_tables/paired_llama34_equal_kv_w4_q10.json"
pdv paired --root "$pdv_run_root" --pattern 'think_memory4_*/*/default.json.gz' --gpu-block --by-case --out "$pdv_tables/paired_think_kv.json"
pdv paired --root "$pdv_run_root" --pattern 'think_memory4_*/v_kv16/default.json.gz' \
    --include 'think_priority4_*/gen2_v2/default.json.gz' --gpu-block --out "$pdv_tables/paired_think_equal_v_kv.json"
pdv paired --root "$pdv_run_root" --pattern 'invariant_perf_*/*/beam_q065.json.gz' --out "$pdv_tables/paired_invariant_q065.json"
pdv paired --root "$pdv_run_root" --pattern 'invariant_perf_*/*/beam_q25.json.gz' --out "$pdv_tables/paired_invariant_q25.json"
pdv paired --root "$pdv_run_root" --pattern 'orm_placement2/*/science.json.gz' --out "$pdv_tables/paired_orm_science.json"
pdv paired --root "$pdv_run_root" --pattern 'orm_placement2/*/coding.json.gz' --out "$pdv_tables/paired_orm_coding.json"
pdv feedback_metrics --root "$pdv_run_root" --out "$pdv_tables/feedback_metrics.json"
pdv verifier_prefix --root "$pdv_run_root" --out "$pdv_tables/verifier_prefix.json"
pdv search_equivalence --root "$pdv_run_root" --out "$pdv_tables/search_equivalence.json"
pdv selection_quality --root "$pdv_run_root" --out "$pdv_tables/selection_quality.json"
pdv tails --root "$pdv_run_root" --out "$pdv_tables/decode_tails.json"
pdv concurrency_tails --root "$pdv_run_root" --out "$pdv_tables/scoring_decode_concurrency.json"
pdv engine_gaps --root "$pdv_run_root" --runs "$pdv_tables/runs.json" --out "$pdv_tables/engine_gaps.json"
pdv jit_audit --root "$pdv_run_root" --out "$pdv_tables/jit_audit.json"
pdv steady --root "$pdv_run_root" --out "$pdv_tables/interior_windows.json"
pdv account --root "$pdv_run_root" --out "$pdv_tables/reservations.json"
pdv watch_summary --root "$pdv_run_root" --reservations "$pdv_tables/reservations.json" --out "$pdv_tables/shared_resource_samples.json"
"$PDV_PLOT_PY" -B -m "$pdv_module.figures" --root "$pdv_run_root" --runs "$pdv_tables/runs.json" \
    --optimizer "$pdv_tables/optimizer.json" --spex "$pdv_tables/spex_results.json" \
    --engine-gaps "$pdv_tables/engine_gaps.json" --priority "$pdv_tables/priority_results.json" \
    --paired-scale "$pdv_tables/paired_8gpu_q25.json" "$pdv_tables/paired_8gpu_q5.json" \
    --jit "$pdv_tables/jit_audit.json" --dag-sim "$pdv_tables/dag_simulation.json" \
    --feedback "$pdv_tables/feedback_metrics.json" \
    --out "$pdv_export/figures"
pdv archive --root "$pdv_run_root" --out "$pdv_export/raw"
