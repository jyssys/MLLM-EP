"""Rebuild request critical paths without reusing the earlier breakdown code."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import save, sha


ORIGINAL={
    "M1":("m1_dense_calibration/pd_v/beam4_g1_low.json.gz",6.047,.685,.427),
    "M2":("pilot_m2_pd_v/pd_v/beam2_low.json.gz",3.896,137.478,.056),
    "M3":("m3_screen_pair/pd_v/beam4_g1_low.json.gz",10.069,.653,.793),
    "M4":("m4_characterization/pd_v/beam2_g1_low.json.gz",6.684,85.555,.053),
    "M5":("m5_characterization/pd_v/beam2_g1_low.json.gz",9.078,1.766,.189),
}
ROLES=("p","d","pd","v_score","v_critique","v_verdict","v_natural")


def rpc(event):
    phase=event["phase"]
    if phase=="generation":
        if "p_submit" in event and "p_ready" in event:
            yield "p",event["p_submit"],event["p_ready"]
        role="pd" if event.get("p_worker") is None else "d"
        for x in event["emissions"]:
            if "d_submit" in x and "d_ready" in x:
                yield role,x["d_submit"],x["d_ready"]
    elif phase=="verification" and "v_submit" in event and "v_ready" in event:
        if "v_verdict_submit" in event:
            yield "v_critique",event["v_submit"],event["v_critique_ready"]
            yield "v_verdict",event["v_verdict_submit"],event["v_ready"]
        else:
            yield ("v_natural" if event["v_type"]=="think" else "v_score"),event["v_submit"],event["v_ready"]


def sweep(intervals, first, last):
    """Disjoint elementary segments. Overlap is not charged twice."""
    cover=defaultdict(float)
    changes=defaultdict(Counter)
    for role,lo,hi in intervals:
        a,b=max(lo,first),min(hi,last)
        if a<b:
            changes[a][role]+=1
            changes[b][role]-=1
    active=Counter()
    prev=first
    for t in sorted({first,last,*changes}):
        names=[x for x,n in active.items() if n]
        role=names[0] if len(names)==1 else ("cross_role_overlap" if names else "host")
        cover[role]+=t-prev
        active.update(changes[t])
        prev=t
    return dict(cover)


def account(row):
    graph={e["id"]:e for e in row["dag"]}
    event=graph.get("answer")
    if not event or row["status"]!="OK":
        return None
    if len(graph)!=len(row["dag"]):
        raise ValueError("A request graph uses duplicate event IDs.")
    finish=event["ended"]
    visited=[]
    critical=[]
    while event:
        if event["id"] in visited:
            raise ValueError("A request graph contains a dependency cycle.")
        visited.append(event["id"])
        for role,a,b in rpc(event):
            critical.append((role,max(a,event["started"]),min(b,event["ended"])))
        parents=[graph[k] for k in event["parents"]]
        parent=max(parents,key=lambda p:p["ended"]) if parents else None
        if parent and parent["ended"]>event["started"]+.0001:
            raise ValueError(f"Dependency overlaps its consumer: {parent['id']} -> {event['id']}")
        event=parent
    wall=finish-row["scheduled"]
    duration=sweep(critical,row["scheduled"],finish)
    if abs(sum(duration.values())-wall)>1e-6 or abs(row["final_ms"]/1000-wall)>1e-5:
        raise ValueError("Independent breakdown does not reconcile to the reported final timestamp.")
    busy=list(r for x in graph.values() for r in rpc(x))
    replay=sweep(busy,row["scheduled"],finish)
    sums=defaultdict(float)
    for role,a,b in busy:
        sums[role]+=max(0.,b-a)
    cover_all=wall-replay.get("host",0.)
    return dict(critical=duration,critical_v_s=sum(v for k,v in duration.items() if k.startswith("v_")),
                all_rpc_sum_s=dict(sums),all_rpc_union_s=cover_all,
                all_rpc_overlap_or_nonexposed_s=sum(sums.values())-cover_all,
                cross_role_overlap_s=replay.get("cross_role_overlap",0.),
                critical_chain=list(reversed(visited)),wall_s=wall,
                feedback_host_s=row.get("feedback_wait_ms",0)/1000,
                p_input_tokens=sum(g["input_tokens"] for g in row["generations"]),
                d_output_tokens=sum(len(b["token_ids"]) for b in row["branches"]),
                v_input_tokens=sum(sum(v.get("input_tokens",())) for v in row["verifications"]),
                v_verdict_input_tokens=sum(sum(v.get("v_verdict_input_tokens",())) for v in row["verifications"]),
                v_output_tokens=sum(v.get("v_output_tokens",0) for v in row["verifications"]),
                v_critique_lengths=[n for v in row["verifications"] for n in v.get("v_critique_output_lengths",())],
                v_groups=len(row["verifications"]),
                v_candidates=sum(v.get("num_inputs",len(v["branches"])) for v in row["verifications"]),
                v_http_calls=sum(("v_submit" in v)+("v_verdict_submit" in v) for v in row["verifications"]),
                cap_count=sum(v.get("v_finish_reasons",{}).get("length",0) for v in row["verifications"]))


def queue_totals(rows):
    out={}
    for lane in rows:
        values=Counter()
        for line in lane["lines"]:
            stem=line.split("{",1)[0].split()[0] if line.split() else ""
            if stem in ("vllm:request_queue_time_seconds_sum","vllm:request_queue_time_seconds_count",
                        "vllm:prompt_tokens_total","vllm:num_preemptions_total"):
                values[stem]+=float(line.split()[-1])
        out[lane["url"]]=dict(role=lane["role"],values=values)
    return out


def deltas(a,b):
    res=[]
    for k,v in b.items():
        if k not in a:
            continue
        diff={m:n-a[k]["values"].get(m,0.) for m,n in v["values"].items()}
        count=diff.get("vllm:request_queue_time_seconds_count",0)
        seconds=diff.get("vllm:request_queue_time_seconds_sum",0)
        res.append(dict(worker=k,role=v["role"],native_sequence_queue_seconds=seconds,
                        native_sequence_queue_count=count,native_queue_mean_s=seconds/count if count>0 else None,
                        prompt_delta=diff.get("vllm:prompt_tokens_total"),preemptions=diff.get("vllm:num_preemptions_total")))
    return res


def distribution(xs):
    return dict(n=len(xs),mean=mean(xs) if xs else None,p50=pct(xs,.5),p95=pct(xs,.95),p99=pct(xs,.99))


def audit(path):
    with gzip.open(path,"rt") as f:
        obj=json.load(f)
    complete=[]
    reasons=Counter(r["status"] for r in obj["rows"])
    for r in obj["rows"]:
        seen=account(r)
        if seen is not None:
            complete.append(dict(id=r["id"],correct=r["correct"],verified=r["verified"],**seen))
    means={k:mean(r["critical"].get(k,0.) for r in complete)
                           for k in (*ROLES,"host","cross_role_overlap")} if complete else {}
    v=sum(n for k,n in means.items() if k.startswith("v_"))
    total=sum(means.values())
    warm0=queue_totals(obj.get("metrics_cold",[]))
    warm1=queue_totals(obj["metrics_before"])
    tail=queue_totals(obj["metrics_after"])
    settings={k:v for k,v in obj["settings"].items() if k in
              ("model","prm","qps","algorithm","width","rounds","fanout","verify_every","request_timeout",
               "v_max_tokens","v_context","think_forced_decision","arrival_seed","temperature")}
    return dict(path=str(path),sha256=sha(path),offered=len(obj["rows"]),status=dict(reasons),
                complete=len(complete),verified=sum(r["verified"] for r in complete),
                correct=sum(r["correct"] for r in complete),path_means_s=means,
                v_share_from_means=v/total if total else None,
                mean_per_request_v_share=mean(r["critical_v_s"]/r["wall_s"] for r in complete) if complete else None,
                caps_candidates=sum(r["cap_count"] for r in complete),caps_requests=sum(r["cap_count"]>0 for r in complete),
                warm_counter_workers=len(warm0),warm_native=deltas(warm0,warm1),
                native_queue=deltas(warm1,tail),raw_settings=settings,
                token_and_work={k:distribution([r[k] for r in complete]) for k in
                    ("p_input_tokens","d_output_tokens","v_input_tokens","v_verdict_input_tokens","v_output_tokens",
                     "v_groups","v_candidates","v_http_calls","feedback_host_s","all_rpc_overlap_or_nonexposed_s",
                     "cross_role_overlap_s","wall_s")},
                critique_lengths=distribution([x for r in complete for x in r["v_critique_lengths"]]),
                physical_gpu_service_demand="NOT_MEASURED_BY_THIS_TRACE",
                rows=complete)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dense-root",type=Path)
    p.add_argument("--trace",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    source=[]
    for model,(rel,pd,v,h) in ORIGINAL.items() if a.dense_root else ():
        x=audit(a.dense_root/rel)
        x.update(pair=model,caption_values_s=dict(pd=pd,v=v,host=h),
            reproduced_to_millisecond=all(abs(value-x["path_means_s"].get(k,0.))<=.00051 for k,value in
                (("pd",pd),("host",h))) and abs(v-sum(n for k,n in x["path_means_s"].items()
                                                if k.startswith("v_")))<=.00051)
        source.append(x)
    source.extend(audit(x) for x in a.trace)
    save(a.out,dict(scope="REANALYSED_NATIVE_HOST_TRACE",traces=source,
         caveat="Critical path uses latest observed parent completion. Verifier prepare and scores are not "
                "GPU compute. Native queue is a sequence-histogram delta, not an additive request-path time."))
    out=a.out.with_suffix(".csv")
    with out.open("x") as f:
        w=csv.writer(f)
        w.writerow(["pair","offered","completed","correct","mean_PD_seconds","mean_V_seconds",
                    "mean_other_seconds","ratio_of_means","mean_of_request_ratios","physical_demand"])
        for r in source:
            x=r["path_means_s"]
            w.writerow([r.get("pair",Path(r["path"]).stem),r["offered"],r["complete"],r["correct"],
                    x.get("pd"),sum(n for k,n in x.items() if k.startswith("v_")),x.get("host"),
                    r["v_share_from_means"],r["mean_per_request_v_share"],r["physical_gpu_service_demand"]])
            print(w.line_num if hasattr(w,"line_num") else r.get("pair",r["path"]),
                  r["v_share_from_means"],r.get("reproduced_to_millisecond"))


if __name__=="__main__":
    main()
