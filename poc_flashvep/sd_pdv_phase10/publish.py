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
    "architecture/architecture_tradeoff.csv":(
        "method k budget workload qps width pd_layout evidence ttft_ratio tpot_ratio "
        "practical_quadrant agg_ttft_p95_ms pd_ttft_p95_ms agg_tpot_p95_ms pd_tpot_p95_ms "
        "agg_e2e_p95_ms pd_e2e_p95_ms agg_queue_screen pd_queue_screen common_queue_screen "
        "ttft_winner balanced_winner streaming_winner"),
    "headroom/oracle_headroom.csv":(
        "method cohort budget workload qps slo scope full_factorial measured_candidates eligible_candidates "
        "joint joint_goodput fixed_k_goodput fixed_allocation_goodput k_first allocation_first "
        "gain_vs_fixed_k gain_vs_balanced_allocation gain_vs_k_first gain_vs_allocation_first"),
    "heldout/method_ablation.csv":(
        "case policy status k layout budget starts complete_repeats eligible predicted_attainment "
        "predicted_goodput attainment attaining offered goodput ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 "
        "request_burst_p95_ms_p95 tok_s oracle_near oracle_regret actual_scope"),
    "heldout/incremental_method.csv":(
        "case c7 c8 identical_arm complete_repeats c7_feasible c8_feasible "
        "old_goodput ours_goodput goodput_change tpot_p95_change ttft_p95_change "
        "e2e_p95_change throughput_change latency_throughput_guard"),
    "heldout/joint_k_replication.csv":(
        "frozen_case repeat layout k evidence scope offered attaining attainment "
        "goodput ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 tok_s"),
    "heldout/sustained_fixed_k_control.csv":(
        "run workload evidence scope supplemental layout k offered attaining attainment "
        "goodput ttft_ms_p95 tpot_ms_p95 e2e_ms_p95 tok_s"),
    "external/external_baseline_reproduction.csv":(
        "system run evidence correctness_status exit_status actual_gpus offered completed "
        "ar_exact ar_checked matched_requests exact normal_output_pairs first_token_divergences "
        "tetris_selector_invocations target_tp draft_tp n turns_timed single_query_tok_s "
        "turn_wall_p50_ms turn_wall_p95_ms same_platform"),
    "external/tp_matched_online_results.csv":(
        "system layout baseline policies method k budget scope slo workload n qps evidence "
        "tp_n native_n tp_attainment native_attainment tp_goodput native_goodput "
        "tp_ttft_p95_ms native_ttft_p95_ms tp_tpot_p95_ms native_tpot_p95_ms tp_e2e_p95_ms native_e2e_p95_ms"),
}


FIGURES=(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22)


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
