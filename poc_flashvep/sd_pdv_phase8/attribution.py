"""Report descriptive same-request latency-gap accounts."""

import argparse
from collections import Counter
from pathlib import Path

from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase7.evaluation import csv_write
from .summary import stats


def contribution(rows, numerator, denominator):
    values=[(numerator(r),denominator(r)) for r in rows]
    values=[(a,b) for a,b in values if a is not None and b is not None and b>0]
    den=sum(b for _,b in values)
    num=sum(a for a,_ in values)
    return dict(paired_requests=len(values),numerator_sum_ms=num,positive_gap_sum_ms=den,
                ratio=num/den if den else None)


def per_output_gap(row,num):
    value=num(row)
    tokens=row["remote"]["output_tokens"]
    if value is None or tokens<2 or tokens!=row["local"]["output_tokens"]:
        return None
    return value/(tokens-1)


def burst(rows):
    use=[r for r in rows if r["local"]["slo_pass"] and not r["remote"]["slo_pass"]
         and r["remote"]["max_positive_burst_ms"] is not None]
    total=sum(r["remote"]["max_positive_burst_ms"] for r in use)
    cat=Counter()
    for r in use:
        cat.update(r["remote"]["max_burst_blocking_components_ms"])
    categories=dict(cat)
    # The elapsed burst interval includes more than just the blocking call.
    categories["outside_recorded_blocking"]=total-sum(cat.values())
    return dict(requests=len(use),unique_documents=len({r["document"] for r in use}),
                total_ms=total,component_sum_ms=categories,
                share={k:v/total for k,v in categories.items()} if total else {})


def initial(rows):
    out={}
    for key in ("dv_initial_observed_call_ms","dv_initial_remote_preparation_ms",
                "dv_initial_gpu_common_ms","initial_feature_bytes","normal_initial_draft_gpu_ms",
                "noncompute_initial_before_first_ms","noncompute_initial_after_first_ms",
                "identified_inside_initial_ms"):
        out[key]=stats([r["remote"][key] for r in rows if r["remote"].get(key) is not None])
    return out


def component_class(key):
    if key in ("prefill_kernel","verify_kernel","ar_kernel","target_mixed_kernel"):
        return key
    if key in ("draft_kernel","draft_init_kernel","draft_mixed_kernel"):
        return "normal_draft_kernel"
    if key in ("sampling_kernel","draft_feature_kernel","rollback_kernel","kv_kernel",
               "state_update_kernel","input_prepare_kernel"):
        return "other_common_device_work"
    if key in ("kv_descriptor_delivery","initial_kv_dependency"):
        return "kv_dependency_or_descriptor"
    if key in ("initial_ready_to_dispatch","after_kv_ready_wait","proposal_return_to_verify_submit"):
        return "observed_execution_resume_boundary"
    if key in ("client_dispatch","http_admission","route_generation"):
        return "dispatch_and_admission"
    if "delivery" in key:
        return "output_delivery"
    if key in ("unattributed","overlap_unresolved") or "blocking_cpu_copy_or_prior_gpu" in key:
        return "unresolved_or_blocking"
    if any(k in key for k in ("control_protocol","reply_protocol","control_prepare_host",
                               "control_serialize_host","reply_decode_submit")):
        return "recorded_remote_protocol_or_staging"
    if "actor_queue" in key:
        return "observed_draft_actor_queue"
    return "other_recorded_host_or_dependency"


def component_delta(rows):
    table=[]
    for window in ("ttft","generation","e2e"):
        function=window+"_components_ms"
        pair=[r for r in rows if function in r["local"] and function in r["remote"]]
        if not pair:
            continue
        sides={}
        for role in ("local","remote"):
            sums=Counter()
            for r in pair:
                for tag,value in r[role][function].items():
                    sums[component_class(tag)]+=value
            sides[role]=sums
        for tag in sorted(sides["local"].keys()|sides["remote"].keys()):
            a,b=(sides[arm][tag]/len(pair) for arm in ("local","remote"))
            table.append(dict(window=window,component=tag,paired_requests=len(pair),
                              local_mean_ms=a,remote_mean_ms=b,delta_mean_ms=b-a))
    return table


def summarize(accounted,run,qualified=None):
    data=read(accounted/(run+".json"))
    all_rows=data["pairs"]
    matched=[x for x in all_rows if x["outputs_equal"]]
    passed=data["qualified"] and qualified is not False
    evidence=("QUALIFIED_PHYSICAL_PAIR" if passed else "DIAGNOSTIC_PHYSICAL_PAIR")
    variants=[]
    for scope,rows in (("ALL_JOINED",all_rows),("FULL_TOKEN_EQUAL",matched)):
        base=dict(run=run,evidence=evidence,scope=scope,method=data["method"],k=data["k"],
                  workload=data["workload"],qps=data["qps"],paired_requests=len(rows),
                  same_shape_cycles=sum(r["same_shape_cycles"] for r in rows),
                  unique_documents=len({r["document"] for r in rows}))
        for k in ("delta_e2e_ms","delta_generation_ms","delta_tpot_ms"):
            base[k]=stats([r[k] for r in rows if r[k] is not None])
        base["delta_ttft_ms"]=stats([r["remote"]["ttft_ms"]-r["local"]["ttft_ms"] for r in rows])
        ratios={}
        for label,num in (
            ("gross_remote_boundary",lambda r:r["dv_remote_noncompute_boundary_ms"]),
            ("same_shape_transition_difference",lambda r:r["dv_paired_transition_difference_ms"]),
            ("identified_remote_within_generation",lambda r:r["remote"]["identified_in_generation_ms"]),
            ("identified_remote_after_avoided_kv",lambda r:r["identified_minus_exposed_kv_ms"]),
            ("identified_remote_after_extended_kv",lambda r:
                 r["remote"]["dv_identified_net_separation_overhead_ms"]-r["kv_extended_ms"]
                 if r["remote"]["dv_identified_net_separation_overhead_ms"] is not None
                 and r["kv_extended_ms"] is not None else None),
        ):
            ratios[label+"_by_positive_generation_gap"]=contribution(rows,num,lambda r:r["delta_generation_ms"])
            ratios[label+"_by_positive_e2e_gap"]=contribution(rows,num,lambda r:r["delta_e2e_ms"])
        for label,num in (
            ("gross_remote_boundary_within_generation",lambda r:r["remote"].get("noncompute_boundary_in_generation_ms")),
            ("identified_remote_within_generation",lambda r:r["remote"]["identified_in_generation_ms"]),
            ("net_identified_minus_kv_within_generation",lambda r:
                 r["remote"]["identified_in_generation_ms"]-r["local"]["kv_exposed_in_generation_ms"]
                 if r["remote"]["identified_in_generation_ms"] is not None
                 and r["local"].get("kv_exposed_in_generation_ms") is not None else None),
        ):
            ratios[label+"_by_positive_generation_gap"]=contribution(rows,num,lambda r:r["delta_generation_ms"])
            ratios[label+"_by_positive_tpot_gap_equal_lengths"]=contribution(
                rows,lambda r:per_output_gap(r,num),lambda r:r["delta_tpot_ms"])
        for label,key,window in (
            ("gross_remote_boundary","noncompute_boundary_in_e2e_ms","e2e"),
            ("extended_observed_boundary","extended_boundary_in_e2e_ms","e2e"),
            ("identified_remote","identified_in_e2e_ms","e2e"),
            ("identified_remote","identified_in_ttft_ms","ttft"),
        ):
            ratios[label+"_within_"+window+"_by_positive_"+window+"_gap"]=contribution(
                rows,lambda r:r["remote"].get(key),lambda r:r["remote"][window+"_ms"]-r["local"][window+"_ms"])
        variants.append(base|dict(ratios=ratios,largest_burst=burst(rows),initial=initial(rows),
                                  paired_components=component_delta(rows)))
    return variants


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--accounted",type=Path)
    p.add_argument("--qualification",type=Path)
    p.add_argument("--run",action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    release=({r["run"]:r["evidence"].startswith("QUALIFIED_") for r in read(a.qualification)}
             if a.qualification else None)
    stats=[r for name in a.run for r in summarize(a.accounted or a.raw/"accounted",name,
           release.get(name,False) if release is not None else None)]
    write(a.out/"latency_attribution.json",stats)
    csv_write(a.out/"positive_gap_ratios.csv",
        [dict(run=r["run"],scope=r["scope"],evidence=r["evidence"],cost=k)|v
         for r in stats for k,v in r["ratios"].items()])
    csv_write(a.out/"paired_component_delta.csv",
        [dict(run=r["run"],scope=r["scope"],evidence=r["evidence"])|v
         for r in stats for v in r["paired_components"]])
    print("Attribution scopes",len(stats),flush=True)


if __name__=="__main__":
    main()
