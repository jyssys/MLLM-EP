"""Extract the established internal-latency metrics without pooling cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.measure import record
from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_static_adaptive_placement.select import qualified
from ..pdv_static_adaptive_placement.tables import csv_out


DENSE = Path("/home/esjung/external/pdv-dense-motivation-20261205")
INTER = Path("/home/esjung/external/pdv-intermediate-verification-20261207")
PLACEMENTS = {"pdv,pdv":"Agg DP2","p,dv":"P/DV","pv,d":"PV/D","pd,v":"PD/V"}
REQUESTS = (
    (1,"Prefill-heavy","P/DV","favorable","new","long_p_screen","long_bon2"),
    (2,"Decode & verification-heavy","P/DV","unfavorable",INTER,"pdvi_m1_scoring_sustain_cal_s1","beam8"),
    (3,"Decode-heavy","PV/D","favorable",DENSE,"m1_beam_two_gpu_matched_load","beam4_g4_q2p5"),
    (4,"Prefill & verification-heavy","PV/D","unfavorable","new","long_pv_screen","long_beam4_k1"),
    (5,"Verification-heavy","PD/V","favorable","new","think_v_screen","think15_beam2_k4"),
    (6,"Prefill & decode-heavy","PD/V","unfavorable","new","long_pd_screen","long_bon4"),
)
CONTROLS = {
    "higher_load":(1,"Prefill-heavy","P/DV","favorable","new","long_p_high","long_bon2_q4"),
    "concise_answer":(1,"Prefill-heavy","P/DV","favorable","new","long_p_concise","long_bon2_concise"),
    "archived_q0p38": (5,"Verification-heavy","PD/V","favorable",INTER,"pdvi_think15_layout_cal_s1","bon2_q0p38"),
    "archived_q0p80": (5,"Verification-heavy","PD/V","favorable",INTER,"pdvi_think15_layout_cal_s1","bon2_q0p80"),
}


def measure(spec):
    case,target,expected,hypothesis,root,scope,arm,path,role=spec
    z=record(path,root)
    if z is None:
        raise ValueError(f"Unrecognized Native trace: {path}")
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    n=z["count"]
    h=z["workload"].get("critical_path_mean_ms",{})
    p=z["distributions"]["initial_prompt_tokens_offered"]
    d=z["distributions"]["selected_trajectory_tokens"]
    finished_times = [min(t["times"][0] for t in r["branches"] if t.get("times"))
                      for r in raw["rows"] if r["status"]=="OK" and any(t.get("times") for t in r["branches"])]
    # This offered-attempt sensitivity does not replace the existing p95.
    # Missing requests occupy the slowest ranks, never disappear.
    offered_idx=int((n-1)*.95)
    conservative_ttft=(pct(finished_times+[max(finished_times)]*(n-len(finished_times)),.95)
                       if finished_times and offered_idx+1<len(finished_times) else None)
    native=z["native"]
    nixl=z.get("nixl",{}).get("d",{})
    valid_warm=qualified(z)
    return dict(case=case,target_regime=target,focal=expected,hypothesis=hypothesis,
                comparison=role,evidence="NEW_NATIVE" if root.name.startswith("pdv-six") else "REUSED_NATIVE",
                experiment=scope,arm=arm,placement=PLACEMENTS[",".join(z["layout"])],
                trace=str(path),trace_sha256=z["sha256"],offer_key=z["arrival_input_key"],
                trace_key=z["trace_key"],offered=n,completed=z["complete"],verified=z["verified"],failed=z["failed"],
                unique_problems=z["unique_problems"],
                vllm_version=z["versions"].get("vllm"),
                gpu_ids=",".join(map(str,z["gpus"])),requested_qps=z["qps"],realized_qps=z["realized_qps"],
                algorithm=z["algorithm"],beam_or_n=z["width"],verifier_interval=z["verify_every"],
                generator_revision=z["generator_rev"],verifier_revision=z["verifier_rev"],dataset=z["dataset"],
                verifier=z["verifier"],seed=z["seed"],generation_budget=z["settings"]["max_tokens"],
                generation_rounds=z["rounds"],
                ttft_p95_ms=z["ttft_ms"]["p95"],tpot_p95_ms=z["tpot_ms"]["p95"],
                ttft_p95_with_failed_tail_bound_ms=conservative_ttft,
                initial_G_p50=p["p50"],initial_G_p95=p["p95"],initial_G_mean=p["mean"],
                output_G_final_p50=d["p50"],output_G_final_p95=d["p95"],
                selected_capped=sum(bool(r.get("selected_capped")) for r in raw["rows"]),
                v_http_attempts_per_offer=z["attempted_api_recorded"]["mean_per_offered"]["v_initial_requests"],
                v_candidates_submitted_per_offer=mean(sum(v.get("num_inputs",0) for v in r["verifications"]
                    if "v_submit" in v) for r in raw["rows"]),
                **{name+"_per_offer": value for name,value in z["per_offered_work"].items()},
                **{role+"_exposed_ms":h.get(role) for role in ("p","d","pd","v","host")},
                **{role+"_queue_mean_ms":native.get(role,{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")
                   for role in ("p","d","agg","v")},
                **{role+"_native_preemptions":native.get(role,{}).get("native_preemptions")
                   for role in ("p","d","agg","v")},
                nixl_transfers=nixl.get("transfers"),nixl_bytes=nixl.get("bytes_transferred"),
                agg_native_cache_hit=z["native_work"].get("agg",{}).get("prefix_hit_fraction"),
                p_native_cache_hit=z["native_work"].get("p",{}).get("prefix_hit_fraction"),
                warm_workers_covered=z["warm"]["qualified"],warm_and_jit_qualified=valid_warm,
                warm_planned=z["warm"]["planned"],warm_completed=z["warm"]["completed"],
                jit_count=len(z["warm"]["jit_in_measurement"]),valid_without_exclusions=z["verified"]==n,
                sustained=z["sustained"]["label"],critique_cap_count=z["verified_with_critique_cap"],
                case_registry_setting="; ".join(f"{k}={v}" for k,v in z["settings"].items() if v is not None))


def jobs(root, mode):
    specs=[]
    for role, entries in (("primary",REQUESTS),*((k,(v,)) for k,v in CONTROLS.items())):
        for params in entries:
            case,target,expected,hypothesis,src,scope,arm_name=params
            new=src=="new"
            if (mode=="old" and new) or (mode=="new" and not new):
                continue
            anchor=root if new else src
            if new and not (anchor/"leases"/(scope+".json")).is_file():
                continue
            for path in sorted((anchor/scope).glob("*/"+arm_name+".json.gz")):
                specs.append((case,target,expected,hypothesis,anchor,scope,arm_name,path,role))
    return specs


def validate(rows):
    for key in sorted({(r["case"],r["comparison"]) for r in rows}):
        cells=[r for r in rows if (r["case"],r["comparison"])==key]
        if len({r["placement"] for r in cells}) != len(cells):
            raise ValueError(f"Repeated placement in {key}.")
        for k in ("offer_key","trace_key","gpu_ids","offered","generator_revision","verifier_revision","requested_qps"):
            if len({r[k] for r in cells})!=1:
                raise ValueError(f"Comparison {key} does not match on {k}.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--mode",choices=("old","new","all"),default="all")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(measure,jobs(a.root,a.mode)))
    validate(rows)
    csv_out(a.out,rows)
    for r in rows:
        print(r["case"],r["comparison"],r["placement"],r["ttft_p95_ms"],r["tpot_p95_ms"],
              (r["verified"],r["offered"]),r["warm_and_jit_qualified"],flush=True)


if __name__=="__main__":
    main()
