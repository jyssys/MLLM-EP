"""Export prompt-free, portable summary tables and selected Phase X figures."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest,read,write
from ..sd_pdv_phase7.evaluation import csv_write


TABLES={
    "motivation/qps_overhead_sweep.csv":(
        "axis source_phase run qps evidence sustainable_scope physical_pairs mean_kv_ms "
        "mean_recurrent_ms kv_exposed_ci95_ms dv_remote_boundary_ci95_ms "
        "ratio_mean_boundary_to_kv ratio_mean_ci95 remote_rounds_mean "
        "dv_boundary_ms_per_observed_cycle observed_physical_cycle_total"),
    "motivation/streaming_observer_diagnostic.csv":(
        "run arm before_p95_ms profile_p95_ms after_p95_ms clean_drift "
        "profile_relative_change burst_guard_met scope"),
    "architecture/architecture_tradeoff.csv":(
        "method k budget workload qps width pd_layout evidence ttft_ratio tpot_ratio "
        "practical_quadrant agg_ttft_p95_ms pd_ttft_p95_ms agg_tpot_p95_ms pd_tpot_p95_ms "
        "agg_e2e_p95_ms pd_e2e_p95_ms agg_queue_screen pd_queue_screen common_queue_screen "
        "ttft_winner balanced_winner streaming_winner"),
    "architecture/architecture_tradeoff_counts.csv":(
        "allocation dimension category practical_quadrant scenarios total_in_category"),
    "headroom/oracle_headroom.csv":(
        "method cohort budget workload qps slo scope full_factorial measured_candidates eligible_candidates "
        "joint joint_goodput fixed_k_goodput fixed_allocation_goodput k_first allocation_first "
        "gain_vs_fixed_k gain_vs_balanced_allocation gain_vs_k_first gain_vs_allocation_first"),
    "heldout/method_ablation.csv":(
        "case policy status k layout budget starts complete_repeats eligible predicted_attainment "
        "predicted_goodput attainment attaining offered goodput ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 "
        "slo_ttft_ms slo_tpot_ms_per_token slo_positive_burst_p95_ms slo_minimum_attainment "
        "request_burst_p95_ms_p95 tok_s oracle_near oracle_regret actual_scope"),
    "heldout/heldout_online_serving.csv":(
        "case repeat k method layout budget evidence offered completed attaining goodput attainment "
        "arrival_window_s queue_growth_req_s queue_screen_pass ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 "
        "request_burst_p95_ms_p95 tok_s round_stat_coverage rounds drafted accepted acceptance "
        "committed_per_round rounds_per_output rounds_per_post_first_output "
        "slo_ttft_ms slo_tpot_ms_per_token slo_positive_burst_p95_ms slo_minimum_attainment"),
    "heldout/prediction_accuracy.csv":(
        "policy evaluated_predictions executed_case_choices actual_eligible predicted_feasible false_feasible "
        "near_oracle near_oracle_denominator exact_allocation exact_k exact_joint oracle_denominator median_regret "
        "candidate_feasibility_precision candidate_feasibility_recall goodput_mae attainment_mae ttft_ms_p95_mae "
        "tpot_ms_p95_mae e2e_ms_p95_mae request_burst_p95_ms_p95_mae"),
    "heldout/incremental_method.csv":(
        "case c7 c8 identical_arm complete_repeats c7_feasible c8_feasible "
        "old_goodput ours_goodput goodput_change tpot_p95_change ttft_p95_change "
        "e2e_p95_change throughput_change latency_throughput_guard"),
    "heldout/joint_k_replication.csv":(
        "frozen_case repeat layout k evidence scope offered attaining attainment "
        "goodput ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 tok_s "
        "slo_ttft_ms slo_tpot_ms_per_token slo_positive_burst_p95_ms slo_minimum_attainment"),
    "heldout/joint_k_replication_paired.csv":(
        "case repeat scope observed_requests unique_documents base new attainment_difference "
        "attainment_difference_ci95 baseline_goodput new_goodput ttft_ms_p95_difference "
        "tpot_ms_p95_difference e2e_ms_p95_difference tpot_paired_delta_mean_ms "
        "tpot_paired_delta_ci95_ms e2e_paired_delta_mean_ms e2e_paired_delta_ci95_ms"),
    "external/external_baseline_reproduction.csv":(
        "system run evidence correctness_status exit_status actual_gpus offered completed "
        "ar_exact ar_checked matched_requests exact normal_output_pairs first_token_divergences "
        "tetris_selector_invocations target_tp draft_tp n turns_timed single_query_tok_s "
        "turn_wall_p50_ms turn_wall_p95_ms same_platform"),
    "external/tp_matched_online_results.csv":(
        "system layout baseline policies method k budget scope slo workload n qps evidence "
        "tp_n native_n tp_attainment native_attainment tp_goodput native_goodput "
        "tp_ttft_p95_ms native_ttft_p95_ms tp_tpot_p95_ms native_tpot_p95_ms tp_e2e_p95_ms native_e2e_p95_ms"),
    "external/external_physical_activity.csv":(
        "process system evidence window_s kernel_records kernel_active identified_collective_ms "
        "observed_copy_activity_ms profile_change clean_drift draft_idle_given_target_active both_active"),
}


FIGURES=range(1,24)


def compile_summary(release,out):
    out.mkdir()
    src_sha={}
    for relative,columns in TABLES.items():
        src=release/relative
        src_sha[relative]=digest(src)
        with src.open(encoding="utf-8") as stream:
            rows=list(csv.DictReader(stream))
        keys=[x for x in columns.split() if rows and x in rows[0]]
        csv_write(out/src.name,[{k:r.get(k) for k in keys} for r in rows]
                  if keys else [{"evidence":"UNMEASURED"}])
    folder=out/"figures"
    folder.mkdir()
    names=[]
    for i in FIGURES:
        for cap in sorted((release/"figures").glob(f"{i:02d}_*.caption.txt")):
            name=cap.name.removesuffix(".caption.txt")
            for fn in (cap.name,name+".png",name+".pdf"):
                src=cap.with_name(fn)
                src_sha[f"figures/{fn}"]=digest(src)
                copy2(src,folder/fn)
            names.append((name,cap.read_text().strip()))
    with (out/"README.md").open("x",encoding="utf-8") as stream:
        stream.write("# Phase X figures and summary tables\n\n"
                     "These summaries contain no prompt text or token arrays.\n"
                     "The full archive preserves the execution and qualification receipts.\n"
                     "Use the evidence field before comparing measurements.\n\n")
        for name,caption in names:
            stream.write(f"- [{name.replace('_',' ')}](figures/{name}.png) "
                         f"([PDF](figures/{name}.pdf)). {caption}\n")
    audit=release/"audit"
    gpu=audit/"gpu_hours.json"
    if gpu.is_file():
        r=read(gpu)
        write(out/"gpu_hours.json",r)
        src_sha["audit/gpu_hours.json"]=digest(gpu)
    files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(out/"manifest.json",dict(aggregate_source_sha256=src_sha,published_sha256=files,
                                   scope="Phase X summary; no raw requests or proprietary code."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    compile_summary(a.release,a.out)


if __name__=="__main__":
    main()
