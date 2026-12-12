"""Build paired estimates, factor slices, and a frozen confirmation choice."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from .serving import collect


MATCHED="QUALIFIED_MATCHED_PHYSICAL_EDGES"
UNMATCHED="QUALIFIED_PROFILES_UNMATCHED_BATCH"
PAIRED_FIELDS=(
    "kv_raw_service_ms","kv_exposed_ms","kv_extended_ms","kv_payload_bytes",
    "dv_remote_noncompute_boundary_ms","dv_local_noncompute_boundary_ms",
    "dv_paired_transition_difference_ms","delta_generation_ms","delta_e2e_ms","delta_ttft_ms","delta_tpot_ms",
    "matched_local_verify_gpu_per_cycle_ms","matched_remote_verify_gpu_per_cycle_ms",
    "local_unattributed_fraction","remote_unattributed_fraction",
)
REMOTE_FIELDS=(
    "dv_narrow_messages_ms","dv_identified_coordination_ms","dv_initial_remote_preparation_ms",
    "dv_v_to_d_noncompute_boundary_ms","dv_d_to_v_noncompute_boundary_ms",
    "dv_initial_gpu_common_ms","dv_initial_observed_call_ms",
    "observed_initial_before_first_ms","observed_initial_after_first_ms",
    "noncompute_initial_before_first_ms","noncompute_initial_after_first_ms",
    "dv_additional_remote_gpu_work_ms","dv_additional_external_coordination_ms",
    "dv_extended_remote_boundary_ms","dv_identified_net_separation_overhead_ms",
    "identified_outside_recurrent_ms","identified_inside_initial_ms",
    "identified_in_ttft_ms","identified_in_generation_ms","identified_in_e2e_ms",
    "noncompute_boundary_in_generation_ms","noncompute_boundary_in_e2e_ms","extended_boundary_in_e2e_ms",
    "dv_unresolved_boundary_ms","initial_feature_bytes","recurrent_feature_bytes",
    "recurrent_proposal_bytes","recurrent_blocking_ms","remote_tagged_kernel_service_ms",
    "remote_tagged_dma_service_ms","observed_actor_queue_ms","physical_coverage",
    "peer_sender_event_wait_ms",
    "admitted_outstanding_at_arrival","observed_remote_outstanding_at_send_mean",
    "observed_actor_queue_depth_at_entry_mean",
    "initial_actor_calls","recurrent_actor_calls",
    "physical_cycles","rounds","acceptance","ttft_ms","tpot_ms","e2e_ms","max_positive_burst_ms",
    "scheduled_candidate_verify_batches","engine_verify_commits","scheduled_candidate_pair_denominator",
    "generation_ms","input_tokens","output_tokens",
)


def stats(values):
    x=np.asarray(values,dtype=float)
    if not len(x):
        return {}
    q=np.quantile(x,(.50,.95,.99))
    return dict(mean=float(np.mean(x)),p50=float(q[0]),p95=float(q[1]),p99=float(q[2]),n=len(x))


def fields(obj,prefix,values):
    return obj | {f"{prefix}_{k}":v for k,v in stats(values).items()}


def document_ci(rows,left,right=None,draws=2000):
    """Return a CI for paired means or for the ratio of their sums."""
    grouped=defaultdict(list)
    for r in rows:
        x=left(r)
        y=right(r) if right else 1.
        if x is not None and y is not None:
            grouped[r["document"]].append((x,y))
    if len(grouped)<4:
        return None
    a=np.asarray([np.asarray(values).sum(axis=0) for values in grouped.values()])
    rng=np.random.default_rng(80518)
    idx=rng.integers(0,len(a),size=(draws,len(a)))
    weight=a[idx].sum(axis=1)
    valid=weight[:,1]>0
    return np.quantile(weight[valid,0]/weight[valid,1],[.025,.975]).tolist() if valid.any() else None


def value(row,key,arm=None):
    return (row if arm is None else row[arm]).get(key)


def ratio(rows,x,y):
    pairs=[(x(a),y(a)) for a in rows if x(a) is not None and y(a) is not None]
    if not pairs:
        return None
    denominator=sum(b for _,b in pairs)
    return sum(a for a,_ in pairs)/denominator if denominator>0 else None


def common_rows(rows):
    return [r for r in rows if r["kv_exposed_ms"] is not None
            and r["kv_exposed_ms"]>0 and r["dv_remote_noncompute_boundary_ms"] is not None]


def paired_estimates(rows,base):
    result=dict(base,requests=len(rows),unique_documents=len({r["document"] for r in rows}),
                same_shape_requests=sum(r["same_shape_cycles"]>0 for r in rows),
                same_shape_cycles=sum(r["same_shape_cycles"] for r in rows),
                same_output_requests=sum(r["outputs_equal"] for r in rows))
    for key in PAIRED_FIELDS:
        result=fields(result,key,[r[key] for r in rows if r.get(key) is not None])
    for key in REMOTE_FIELDS:
        result=fields(result,"remote_"+key,[r["remote"][key] for r in rows
                                           if r["remote"].get(key) is not None])
    measured_rounds=[r for r in rows if r["remote"]["rounds"] is not None]
    nsum=sum(r["remote"]["rounds"] for r in measured_rounds)
    known_tokens=sum(r["remote"]["output_tokens"] for r in measured_rounds)
    osum=sum(r["remote"]["output_tokens"] for r in rows)
    proposed=sum(r["remote"]["proposed_tokens"] or 0 for r in measured_rounds)
    accepted=sum(r["remote"]["accepted_tokens"] or 0 for r in measured_rounds)
    result["observed_round_total"]=nsum
    result["round_counter_request_count"]=len(measured_rounds)
    result["committed_tokens_with_round_counter"]=known_tokens
    result["total_proposals"]=proposed
    result["total_accepted_draft_tokens"]=accepted
    result["aggregate_acceptance"]=accepted/proposed if proposed else None
    result["actual_rounds_per_committed_token"]=nsum/known_tokens if known_tokens else None
    result["committed_tokens_per_reported_round"]=known_tokens/nsum if nsum else None
    count=sum(r["remote"]["physical_cycles"] for r in rows)
    result["observed_physical_cycle_total"]=count
    scheduler_rows=[r for r in rows if "scheduled_candidate_pair_denominator" in r["remote"]]
    total_eligible_gaps=sum(r["remote"]["scheduled_candidate_pair_denominator"] for r in scheduler_rows)
    result["observed_vs_scheduled_candidate_pair_coverage"]=(
        sum(r["remote"]["physical_cycles"] for r in scheduler_rows)/total_eligible_gaps
        if total_eligible_gaps else None)
    red=lambda r:r["dv_remote_noncompute_boundary_ms"]
    blue=lambda r:r["kv_exposed_ms"]
    common=common_rows(rows)
    paired_diff=[red(r)-blue(r) for r in common]
    result=fields(result,"dv_minus_kv_ms",paired_diff)
    result["kv_exposed_ci95_ms"]=document_ci(common,blue)
    result["dv_remote_boundary_ci95_ms"]=document_ci(common,red)
    result["paired_dv_minus_kv_ci95_ms"]=document_ci(common,lambda r:red(r)-blue(r))
    result["ratio_mean_boundary_to_kv"]=ratio(common,red,blue)
    result["ratio_mean_ci95"]=document_ci(common,red,blue)
    result["median_paired_boundary_to_kv"]=(float(np.median([red(r)/blue(r) for r in common]))
                                            if common else None)
    result["median_paired_boundary_to_kv_ci95"] = document_median_ratio_ci(common,red,blue)
    result["dv_boundary_ms_per_observed_cycle"]=(sum(red(r) or 0. for r in rows)/count if count else None)
    result["dv_boundary_ms_per_committed_token"]=(sum(red(r) or 0. for r in rows)/osum
                                                   if osum and count else None)
    with_actor=[r["remote"] for r in rows if r["remote"]["recurrent_actor_calls"]>0]
    calls=sum(r["recurrent_actor_calls"] for r in with_actor)
    result["observed_recurrent_protocol_ms_per_call"]=(
        sum(r["dv_narrow_messages_ms"] or 0. for r in with_actor)/calls if calls else None)
    total_calls=calls+sum(r["initial_actor_calls"] for r in with_actor)
    result["observed_actor_queue_ms_per_linked_call"]=(
        sum(r["observed_actor_queue_ms"] or 0. for r in with_actor)/total_calls if total_calls else None)
    result["ratio_extended_to_extended_kv"]=ratio(rows,
        lambda r:r["remote"]["dv_extended_remote_boundary_ms"],lambda r:r["kv_extended_ms"])
    extended=[r for r in rows if r["kv_extended_ms"] is not None
              and r["remote"]["dv_extended_remote_boundary_ms"] is not None]
    for name,field in (
        ("paired_extended_kv",lambda r:r["kv_extended_ms"]),
        ("paired_extended_dv",lambda r:r["remote"]["dv_extended_remote_boundary_ms"]),
    ):
        result=fields(result,name+"_ms",[field(r) for r in extended])
        result[name+"_ci95_ms"]=document_ci(extended,field)
    known_payload=[r["remote"] for r in rows if all(r["remote"][k] is not None
                     for k in ("recurrent_feature_bytes","recurrent_proposal_bytes"))]
    payload_output=sum(r["output_tokens"] for r in known_payload)
    result["recurrent_payload_bytes_per_committed_token"]=(
        sum(r["recurrent_feature_bytes"]+r["recurrent_proposal_bytes"] for r in known_payload)/payload_output
        if payload_output else None)
    result["ratio_identified_to_kv"]=ratio(rows,
         lambda r:r["remote"]["dv_identified_net_separation_overhead_ms"],blue)
    result["ratio_matched_transition_difference_to_kv"]=ratio(rows,
         lambda r:r["dv_paired_transition_difference_ms"],blue)
    result["ratio_matched_verify_device_time_remote_to_local"]=ratio(rows,
         lambda r:r["matched_remote_verify_gpu_per_cycle_ms"]*r["same_shape_cycles"]
         if r["matched_remote_verify_gpu_per_cycle_ms"] is not None else None,
         lambda r:r["matched_local_verify_gpu_per_cycle_ms"]*r["same_shape_cycles"]
         if r["matched_local_verify_gpu_per_cycle_ms"] is not None else None)
    result["red_share_of_generation"]=ratio(common,red,lambda r:r["remote"]["generation_ms"])
    result["red_share_of_e2e"]=ratio(common,red,lambda r:r["remote"]["e2e_ms"])
    for metric in ("ttft","tpot","generation","e2e"):
        result["delta_"+metric+"_ci95_ms"]=document_ci(rows,lambda r:r.get("delta_"+metric+"_ms"))
    for window in ("ttft","generation","e2e"):
        result["identified_share_of_"+window]=ratio(common,
            lambda r:r["remote"].get("identified_in_"+window+"_ms"),
            lambda r:r["remote"][window+"_ms"])
    joint=[r for r in rows if r["delta_generation_ms"]>0 and red(r) is not None]
    result["positive_generation_gap_requests"]=len(joint)
    for label,left,group in (
        ("gross_boundary",red,joint),
        ("matched_transition_difference",lambda r:r["dv_paired_transition_difference_ms"],joint),
        ("identified_generation",lambda r:r["remote"]["identified_in_generation_ms"],joint)
    ):
        result[label+"_to_positive_generation_gap"]=ratio(group,left,lambda r:r["delta_generation_ms"])
    return result


def absolute_shape(rows):
    shapes=sorted({(r["remote"]["input_tokens"],r["remote"]["output_tokens"]) for r in rows})
    return list(shapes[0]) if len(shapes)==1 else [None,None]


def eligible_load(run,measurements):
    candidates=[r for r in measurements if r["run"]==run and r["part"]!=1]
    if len({r["layout"] for r in candidates})!=2:
        return "UNKNOWN_LOAD"
    if all(r["common_capacity_candidate"] for r in candidates):
        return "COMMON_SUSTAINABLE_SCREEN"
    if all(r["queue_screen_pass"] for r in candidates):
        return "SLO_INELIGIBLE_QUEUE_SCREEN"
    return "QUEUE_SCREEN_NOT_PASSED"


def accepted_bin(x):
    return min(4,int(x*10)) if x is not None and x>=0 else None


def round_bin(x):
    if not x:
        return None
    return int(x//40)*40


def bucket(rows,assign):
    table=defaultdict(list)
    for r in rows:
        key=assign(r)
        if key is not None:
            table[key].append(r)
    return sorted(table.items())


def collect_evidence(raw,measurements,accounted,correctness=(),require_target_ar=False):
    estimates,qualifiers=[],[]
    requests,blocks,initial,gaps,edges=[],[],[],[],[]
    acceptance,rounds=[],[]
    all_rows={}
    ar=defaultdict(list)
    for row in correctness:
        ar[row["run"]].append(row)
    for f in sorted(accounted.glob("*.json")):
        if f.name=="analysis_receipt.json":
            continue
        run=f.stem
        d=read(f)
        rows=d.pop("pairs")
        valid_reference=not any(x["mismatches"] or x["ambiguous_target_reference"] for x in ar[run])
        full_reference=len(ar[run])==2 and all(x["fully_referenced"] for x in ar[run])
        target_reason=("TARGET_AR_MISMATCH" if not valid_reference else
                       "TARGET_AR_COVERAGE" if require_target_ar and not full_reference else None)
        if target_reason:
            for row in rows:
                row["evidence"]="DIAGNOSTIC_"+target_reason
            for edge in d.get("matched_edges",[]):
                edge["evidence"]="DIAGNOSTIC_"+target_reason
        edges.extend(dict(run=run,method=d["method"],k=d["k"],workload=d["workload"],qps=d["qps"])|row
                     for row in d.pop("matched_edges",[]))
        classic=common_rows(rows)
        # Use one predeclared request scope for the two main curves. Initial
        # measurements remain available even when a request has no recurrent
        # pure cycle. A diagnostic is never re-labeled by a ratio threshold.
        qualified=[r for r in classic if r["evidence"] in {MATCHED,UNMATCHED}]
        usable=qualified if qualified else classic
        label=(MATCHED if any(r["same_shape_cycles"] for r in qualified) else UNMATCHED) if qualified else "DIAGNOSTIC"
        inv=read(raw/"runs"/run/"invocation.json")
        args=inv["argv"]
        split=args[args.index("--split")+1]
        budget=len(inv["gpus"])
        shape=absolute_shape(usable)
        base=dict(run=run,source=str(f.relative_to(raw)),method=d["method"],k=d["k"],workload=d["workload"],
                  qps=d["qps"],budget=budget,split=split,input_tokens=shape[0],output_tokens=shape[1],
                  physical_gpu_ids=inv["gpus"],
                  batch_invariant="--batch-invariant" in args,
                  warm_output_cap=d["remote"].get("cohort_contract",{}).get("warm_output_cap"),
                  observer_qualified=d["qualified"],evidence=label,
                  target_AR_full_new_reference=full_reference,target_AR_evidence_reason=target_reason,
                  target_AR_observed_mismatch=not valid_reference,target_AR_required=require_target_ar,
                  sustainable_scope=eligible_load(run,measurements),physical_pairs=len(rows),
                  arrival=args[args.index("--arrival")+1] if "--arrival" in args else None)
        remote=d["remote"]
        clean_rows=[r for r in measurements if r["run"]==run and r["layout"]==remote["layout"] and r["part"] in (0,2)]
        loads=[r["achieved_steady_req_s"] for r in clean_rows if r["achieved_steady_req_s"] is not None]
        base["remote_clean_achieved_steady_req_s"]=float(np.mean(loads)) if loads else None
        for role in ("draft","target"):
            metrics=[remote["devices"][t]["active_fraction"] for t in remote.get(role+"_device_ids",{}) or {}
                     if t in remote["devices"]]
            base[f"remote_{role}_kernel_active_percent"]=float(np.mean(metrics))*100 if metrics else None
        estimate=paired_estimates(usable,base)
        strong=([r for r in usable if r["same_shape_cycles"]>0 and r["outputs_equal"]])
        estimate["matched_shape_estimate"]=paired_estimates(strong,{}) if strong else None
        estimates.append(estimate)
        qualifiers.append(base | d | dict(accounting_sha256=digest(f)))
        all_rows[run]=usable
        for row in rows:
            common=dict(run=run,evidence=row["evidence"],ordinal=row["ordinal"],document=row["document"],
                        method=d["method"],k=d["k"],qps=d["qps"],workload=d["workload"],
                        outputs_equal=row["outputs_equal"],same_shape_cycles=row["same_shape_cycles"])
            u,v=row["local"],row["remote"]
            canonical={f:v.get(f) for f in REMOTE_FIELDS if f.startswith("dv_") and f not in row}
            canonical["dv_initial_local_preparation_ms"]=u["dv_initial_local_preparation_ms"]
            legacy_boundary=v["remote_only_noncommon_gap_ceiling_ms"]
            legacy=dict(kv_backend_ms=u["kv_raw_service_ms"],narrow_messages_ms=v["dv_narrow_messages_ms"],
                        remote_only_noncommon_gap_ceiling_ms=legacy_boundary,
                        remote_only_noncommon_gap_ceiling_generation_share=(
                            legacy_boundary/v["generation_ms"]
                            if legacy_boundary is not None and v["generation_ms"]>0 else None))
            requests.append(common | canonical | legacy | {k:x for k,x in row.items() if k not in {"local","remote"}}
                | {f"remote_{k}":x for k,x in v.items()} | {f"local_{k}":x for k,x in u.items()})
            blocks.append(common | {k:v[k] for k in ("recurrent_blocking_ms","initial_blocking_ms",
                                                     "max_positive_burst_ms")} |
                {f"{region}_{k}_ms":x for region in ("blocking_components_ms","initial_blocking_components_ms",
                                                    "max_burst_blocking_components_ms")
                 for k,x in v[region].items()})
            initial.append(common | {k:v.get(k) for k in ("input_tokens","output_tokens","initial_feature_bytes",
                                "dv_initial_remote_preparation_ms","dv_initial_observed_call_ms","dv_initial_protocol_ms",
                                "observed_initial_before_first_ms","observed_initial_after_first_ms",
                                "noncompute_initial_before_first_ms","noncompute_initial_after_first_ms",
                                "dv_initial_gpu_common_ms","ttft_ms","ttft_components_ms",
                                "initial_tagged_staging_ms","normal_initial_draft_gpu_ms")} |
                           {f"local_{k}":u[k] for k in ("ttft_ms","ttft_components_ms","dv_initial_local_preparation_ms",
                                                        "kv_raw_service_ms","kv_exposed_ms","kv_extended_ms")})
            gaps.append(common | {k:x for k,x in row.items() if k not in {"local","remote"}} |
                        dict(local_slo_pass=u["slo_pass"],remote_slo_pass=v["slo_pass"],
                             local_tpot_ms=u["tpot_ms"],remote_tpot_ms=v["tpot_ms"],
                             local_e2e_ms=u["e2e_ms"],remote_e2e_ms=v["e2e_ms"]))
        for j,c in bucket(usable,lambda r:accepted_bin(r["remote"]["acceptance"])):
            acceptance.append(paired_estimates(c,base | dict(bin_low=j/10,bin_high=(j+1)/10 if j<4 else 1.)))
        for j,c in bucket(usable,lambda r:round_bin(r["remote"]["rounds"])):
            rounds.append(paired_estimates(c,base | dict(round_bin_low=j,round_bin_high=j+40)))
    return estimates,qualifiers,requests,blocks,initial,gaps,edges,acceptance,rounds,all_rows


def interaction(rows,low,high,short,long):
    """Estimate the load-by-length contrast for common observed documents."""
    if any(not part for part in rows):
        return dict(evidence="UNMEASURED",reason="One or more qualified cells are missing.")
    lookup=[]
    for part in rows:
        d=defaultdict(list)
        for r in part:
            d[r["document"]].append(r["dv_remote_noncompute_boundary_ms"])
        lookup.append(d)
    docs=sorted(set.intersection(*(set(x) for x in lookup)))
    if not docs:
        return dict(evidence="NO_COMMON_DOCUMENTS",common_documents=0)
    means=[float(np.mean([np.mean(cell[d]) for d in docs])) for cell in lookup]
    paired=[dict(document=doc,contrast=float(
        np.mean(lookup[3][doc])-np.mean(lookup[2][doc])
        -np.mean(lookup[1][doc])+np.mean(lookup[0][doc]))) for doc in docs]
    return dict(evidence="OBSERVED_MATCHED_DOCUMENT_CONTRAST",common_documents=len(docs),
                low_qps=low,high_qps=high,short_output=short,long_output=long,
                common_document_cell_means_ms=means,
                length_effect_first_condition_ms=means[1]-means[0],
                length_effect_second_condition_ms=means[3]-means[2],
                contrast_ms=stats([r["contrast"] for r in paired]),
                ci95_ms=document_ci(paired,lambda r:r["contrast"]))


def factorial_result(label,names,lookup,by_run):
    rows=[lookup.get(name,{}) for name in names]
    first,second,third,_=rows
    same_devices=len({tuple(r.get("physical_gpu_ids",[])) for r in rows})==1 and bool(rows[0])
    qualified=[by_run.get(name,[]) if r.get("evidence") in (MATCHED,UNMATCHED) else []
               for name,r in zip(names,rows,strict=True)]
    contrast=interaction(qualified if same_devices else [[],[],[],[]],
                         first.get("qps"),third.get("qps"),
                         first.get("output_tokens"),second.get("output_tokens"))
    contract_keys=("run","physical_gpu_ids","input_tokens","output_tokens","qps","method","k","evidence")
    contrast.update(
        factorial=label,runs=names,same_gpu_set=same_devices,
        contract=[{k:r.get(k) for k in contract_keys} for r in rows],
        cell_load_scopes=[r.get("sustainable_scope","UNMEASURED") for r in rows])
    contrast["all_cells_common_sustainable_screen"]=all(
        x=="COMMON_SUSTAINABLE_SCREEN" for x in contrast["cell_load_scopes"])
    return contrast


def axis_neighbors(label,axis,estimates,by_run):
    """Use common captured documents to compare adjacent measured settings."""
    groups=defaultdict(dict)
    factors=("input_tokens","output_tokens","qps","k")
    for r in sorted(estimates,key=lambda v:v["run"],reverse=True):
        if r["evidence"] not in (MATCHED,UNMATCHED) or r.get(axis) is None:
            continue
        key=tuple([r["method"],tuple(r["physical_gpu_ids"]),r["batch_invariant"],r["split"],
                   r.get("warm_output_cap") if axis=="k" else None,
                   *(r[x] for x in factors if x!=axis)])
        groups[key][r[axis]]=r
    results=[]
    for series in groups.values():
        ordered=[series[k] for k in sorted(series)]
        for a,b in zip(ordered,ordered[1:]):
            arms=[]
            for r in (a,b):
                estimates_by_doc=defaultdict(list)
                for q in by_run[r["run"]]:
                    estimates_by_doc[q["document"]].append(
                        (q["kv_exposed_ms"],q["dv_remote_noncompute_boundary_ms"],
                         q["remote"]["physical_cycles"]))
                arms.append(estimates_by_doc)
            docs=sorted(arms[0].keys()&arms[1].keys())
            if not docs:
                continue
            left,right=({d:np.mean(x[d],axis=0) for d in docs} for x in arms)
            result=dict(axis=label,left=a["run"],right=b["run"],left_value=a[axis],right_value=b[axis],
                        common_documents=len(docs),evidence="QUALIFIED_COMMON_DOCS_OBSERVED",
                        common_sustainable_screen=all(r["sustainable_scope"]=="COMMON_SUSTAINABLE_SCREEN"
                                                      for r in (a,b)))
            for idx,name in ((0,"kv"),(1,"boundary")):
                delta=[dict(document=d,y=right[d][idx]-left[d][idx]) for d in docs]
                result[f"delta_{name}_mean_ms"]=float(np.mean([r["y"] for r in delta]))
                result[f"delta_{name}_ci95_ms"]=document_ci(delta,lambda r:r["y"])
            means=[]
            for side,cohort in (("left",left),("right",right)):
                mean=np.mean(list(cohort.values()),axis=0)
                means.append(mean)
                result[side+"_kv_mean_ms"],result[side+"_boundary_mean_ms"],result[side+"_observed_cycles"]=map(float,mean)
                result[side+"_ratio_of_document_means"]=float(mean[1]/mean[0])
            (_,b0,c0),(_,b1,c1)=means
            if c0>0 and c1>0:
                r0,r1=b0/c0,b1/c1
                result.update(earlier_ms_per_observed_cycle=float(r0),later_ms_per_observed_cycle=float(r1),
                              count_term_ms=float((c1-c0)*r0),
                              per_cycle_term_ms=float(c1*(r1-r0)),
                              term_scope="Descriptive two-term identity using only observed cycles.")
            results.append(result)
    return results


def select_representative(estimates):
    candidates=[r for r in estimates if r["split"]=="screen"
                and r["evidence"]==MATCHED and r["unique_documents"]>=8
                and r["sustainable_scope"]=="COMMON_SUSTAINABLE_SCREEN"
                and r["ratio_mean_boundary_to_kv"] is not None
                and r["input_tokens"] is not None and r["output_tokens"] is not None]
    ranked=sorted(candidates,key=lambda r:(-r["ratio_mean_boundary_to_kv"],r["run"]))
    return dict(rule="Qualified, same-shape evidence present, at least eight distinct documents, common "
                    "capacity screen. Rank by gross mean Level 3 / mean exposed KV. Keep all absolute costs.",
                candidates=[{k:r[k] for k in ("run","ratio_mean_boundary_to_kv",
                    "dv_remote_noncompute_boundary_ms_mean","kv_exposed_ms_mean",
                    "red_share_of_generation","unique_documents","input_tokens","output_tokens","qps","k","method",
                    "arrival","budget")} for r in ranked],
                winner=ranked[0]["run"] if ranked else None,
                sustained_reference="DFlash K15, 3 GPU, QPS 6.4, N1280, fixed before discovery")


def document_median_ratio_ci(rows,left,right,draws=1000):
    grouped=defaultdict(list)
    for r in rows:
        if right(r)>0:
            grouped[r["document"]].append(left(r)/right(r))
    if len(grouped)<4:
        return None
    values=list(grouped.values())
    rng=np.random.default_rng(80519)
    idx=rng.integers(0,len(values),size=(draws,len(values)))
    medians=[np.median(np.concatenate([values[j] for j in draw])) for draw in idx]
    return np.quantile(medians,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--accounted",type=Path)
    p.add_argument("--correctness",type=Path)
    p.add_argument("--require-target-ar",action="store_true")
    p.add_argument("--representative",default="",help="Name a preregistered qualified displayed run.")
    p.add_argument("--interaction",nargs=4,metavar=("SHORT_LOW","LONG_LOW","SHORT_HIGH","LONG_HIGH"))
    p.add_argument("--factorial",action="append",nargs=5,
                   metavar=("LABEL","CELL_A0_B0","CELL_A1_B0","CELL_A0_B1","CELL_A1_B1"),default=[])
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a new summary directory.")
    if a.require_target_ar and not a.correctness:
        p.error("Pass the same-TP Target AR receipt for qualification.")
    measurements=collect(a.raw)
    estimates,qual,req,block,init,gap,edges,acc,rounds,by_run=collect_evidence(
        a.raw,measurements,a.accounted or a.raw/"accounted",read(a.correctness) if a.correctness else (),
        require_target_ar=a.require_target_ar)
    input_rows=[r for r in estimates if r["run"].startswith("sweep_in_")]
    input_secondary=[r for r in estimates if r["run"].startswith("lowload_in_")]
    output_rows=[r for r in estimates if r["run"].startswith("sweep_out_")]
    output_secondary=[r for r in estimates if r["run"] in {"sweep_in_i4k","interaction_i4k_o1024",
                                                          "lowload_in_i16k"}
                      or r["run"].startswith("lowload_out_")]
    load_rows=[r for r in estimates if r["run"].startswith("sweep_load_")]
    k_rows=[r for r in estimates if r["run"].startswith("sweep_k_")]
    neighbors=[row for label,key,table in (
        ("input","input_tokens",input_rows+input_secondary),("output","output_tokens",output_rows+output_secondary),
        ("qps","qps",load_rows),("k","k",k_rows))
        for row in axis_neighbors(label,key,table,by_run)]
    extended_keys=("run","ordinal","evidence","workload","method","k","qps","outputs_equal",
                   "same_shape_cycles","kv_raw_service_ms","kv_exposed_ms","kv_extended_ms",
                   "dv_local_noncompute_boundary_ms","dv_remote_noncompute_boundary_ms",
                   "dv_paired_transition_difference_ms") + tuple("remote_"+v for v in REMOTE_FIELDS
                        if v.startswith(("dv_","initial_","observed_initial_","noncompute_initial_","identified_")))
    extensions=[{k:r.get(k) for k in extended_keys}|dict(
        remote_extended_components_ms=r.get("remote_extended_observed_components_ms"))
        for r in req]
    lookup={r["run"]:r for r in estimates}
    if a.representative and lookup.get(a.representative,{}).get("evidence") not in (MATCHED,UNMATCHED):
        p.error("The displayed representative must have qualified evidence.")
    contrast=(factorial_result("output_by_load",a.interaction,lookup,by_run) if a.interaction
              else dict(evidence="UNMEASURED"))
    factor_extra=[factorial_result(label,cells,lookup,by_run) for label,*cells in a.factorial]
    a.out.mkdir(parents=True)
    for filename,table in (
        ("communication_requests",req),("communication_crossover",estimates),
        ("extended_boundary_accounting",extensions),("blocking_decomposition",block),
        ("physical_edge_pairs",edges),
        ("initial_draft_preparation",init),("paired_latency_gap",gap),("input_sweep",input_rows+input_secondary),
        ("output_sweep",output_rows+output_secondary),("qps_sweep",load_rows),("acceptance_sweep",acc),
        ("speculation_k_sweep",k_rows),("round_count_sweep",rounds),
        ("sustained_longbench_accounting",[r for r in req if r["workload"]=="w6"]),
        ("interaction_results",[contrast,*factor_extra]),("adjacent_matched_axis",neighbors),
        ("online_serving",measurements)
    ):
        csv_write(a.out/(filename+".csv"),table or [dict(
            evidence="UNMEASURED",reason="No completed observation for this table.")])
    write(a.out/"qualification_receipts.json",qual)
    selection=select_representative(estimates)
    selection["displayed_case"]=a.representative or None
    case_fields=("run","evidence","requests","unique_documents","ratio_mean_boundary_to_kv",
                 "ratio_mean_ci95","red_share_of_generation","target_AR_full_new_reference")
    selection["confirmation_estimates"]=[{k:r.get(k) for k in case_fields} for r in estimates
        if r["run"].startswith("confirm_bridge_") or r["run"].startswith("longbench_q64_heldout_")]
    selection["holding_run_receipts"]="See the separate analysis receipt for jobs without a physical cohort."
    write(a.out/"representative_workload_selection.json",selection)
    load_lock=a.raw/"load_grid_lock.json"
    write(a.out/"results.json",dict(estimates=estimates,serving=measurements,
          acceptance=acc,rounds=rounds,interaction=contrast,additional_factorials=factor_extra,
          adjacent_common_documents=neighbors,
          paired_request_count=len(req),
          registered_physical_qps=read(load_lock)["physical_qps"] if load_lock.is_file() else [],
          cost_scope="Observed bounds and additional identified work are separate."))
    print("Physical comparisons",len(estimates),"paired requests",len(req),
          "serving cohorts",len(measurements),flush=True)


if __name__=="__main__":
    main()
