"""Measure search barriers and host-side free lanes from the actual request graph."""
import argparse
import math
from pathlib import Path
from statistics import mean, pvariance

from ..pd_tts_salience_workload_reduction.profile_b import length, union
from ..pd_verification_disaggregation.run import qstats
from .probe import load, write


def generator_descendants(dag):
    reachable=set()
    for event in reversed(dag):
        if event["phase"]=="generation" or event["id"] in reachable:
            reachable.update(event["parents"])
    return reachable


def summarize(data):
    lo=data["zero"]
    hi=max(r["done"] for r in data["rows"])
    if hi<=lo:
        raise ValueError("Invalid client measurement window.")
    groups=[r for r in data["rows"] if r["status"]=="OK"]
    barriers=[]
    v_rpc=[]
    d_stream=[]
    ancestry=[]
    runnable=[]
    survival=[]
    rpc_starts={}
    for r in groups:
        affects=generator_descendants(r["dag"])
        gated=0
        for i,e in enumerate(r["verifications"]):
            span=(e["v_submit"],e["v_ready"])
            v_rpc.append(span)
            rpc_starts[e.get("server_id") or (r["id"],i)]=e["v_submit"]
            if "v_verdict_submit" in e:
                rpc_starts[(r["id"],i,"verdict")]=e["v_verdict_submit"]
            if e.get("blocking") and e["id"] in affects:
                barriers.append((e["started"],e["ended"]))
                gated+=1
        ancestry.append(gated)
        for e in r["dag"]:
            if e["id"].startswith("expand"):
                runnable.append(e["runnable_branches"])
            if e["phase"]=="controller" and "all_children" in e:
                submitted=set(e["all_children"])
                if submitted:
                    survival.append(len(submitted.intersection(e["selected"]))/len(submitted))
        for g in r["generations"]:
            d_stream.extend((x["d_submit"],x["d_ready"]) for x in g["emissions"]
                            if x.get("d_ready") is not None)
    d=union(d_stream,lo,hi)
    v=union(v_rpc,lo,hi)
    b=union(barriers,lo,hi)
    # Capacity of the union difference by inclusion and exclusion.
    overlap=lambda a,w: max(0.,length(a)+length(w)-length(union(a+w,lo,hi)))
    interval=.1
    windows=[0]*max(1,math.ceil((hi-lo)/interval))
    arrivals=sorted(rpc_starts.values())
    for at in arrivals:
        windows[min(len(windows)-1,max(0,int((at-lo)/interval)))]+=1
    return dict(offered=len(data["rows"]),completed=len(groups),
                measurement_s=hi-lo,feedback_gates_per_completed=qstats(ancestry),
                feedback_gates_total=sum(ancestry),runnable_at_expansion=qstats(runnable),
                selected_new_children_fraction=qstats(survival),
                v_logical_ready_per_observed_second=len(v_rpc)/(hi-lo),
                v_http_submissions_per_observed_second=len(arrivals)/(hi-lo),
                v_interarrival_ms=qstats([(b-a)*1000 for a,b in zip(arrivals,arrivals[1:])]),
                v_arrivals_100ms=qstats(windows),v_arrival_dispersion_100ms=pvariance(windows)/mean(windows)
                    if mean(windows) else None,
                v_rpc_union_s=length(v),d_client_stream_union_s=length(d),
                feedback_gate_union_s=length(b),v_overlap_any_d_stream_s=overlap(v,d),
                gate_without_any_d_stream_s=max(0.,length(b)-overlap(b,d)),
                limitation="Client RPC intervals over completed work. No stream is not GPU idle or a scheduler-ready state.")


def frozen_overlap(trace):
    def overlap(a,b,lo,hi):
        ax,bx=union(a,lo,hi),union(b,lo,hi)
        return max(0.,length(ax)+length(bx)-length(union(ax+bx,lo,hi)))
    within_g_v=[]
    within_v_concurrent=[]
    all_g,all_v=[],[]
    for row in trace["rows"]:
        if row["status"]!="OK":
            continue
        g=[(e["started"],e["ended"]) for e in row["generations"]]
        v=[(e["v_submit"],e["v_ready"]) for e in row["verifications"]]
        lo,hi=row["scheduled"],row["done"]
        within_g_v.append(overlap(g,v,lo,hi))
        within_v_concurrent.append(max(0.,length(v)-length(union(v,lo,hi))))
        all_g.extend(g)
        all_v.extend(v)
    stop=max(r["done"] for r in trace["rows"])
    start=trace["zero"]
    return dict(evidence="MEASURED_NATIVE_CONTROLLED_REPLAY",offered=len(trace["rows"]),
                completed=len(within_g_v),measurement_s=stop-start,
                within_request_g_v_overlap_s=qstats(within_g_v),
                within_request_v_sum_minus_union_s=qstats(within_v_concurrent),
                any_request_g_v_overlap_s=overlap(all_g,all_v,start,stop),
                g_rpc_union_s=length(union(all_g,start,stop)),v_rpc_union_s=length(union(all_v,start,stop)),
                limitation="Host RPC intervals, including queues; not GPU occupancy or verified live search.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data={}
    for prefix,pattern in (
        ("held", "held3_*/*/beam*.json.gz"),("low","followup3_*/*/beam*.json.gz"),
        ("live","pin_3g_345/*/pin_v*.json.gz"),("think","cross2_think/*/math*.json.gz"),
        ("think4","cross4_think_*/*/*.json.gz"),("warm4","scale_warm4_*/*/beam*.json.gz"),
        ("m1","m1_3g_*/beam_q065.json.gz"),("scale","scale_warm8/*/beam*.json.gz")):
        for path in sorted(a.root.glob(pattern)):
            cell=load(path)
            if cell["summary"]["completed"]:
                data[str(path.relative_to(a.root))]=dict(cohort=prefix,**summarize(cell))
    for pattern in ("feedback_think_replay4_*/*/*.json.gz","feedback_think_mechanism4_*/*/*.json.gz"):
        for path in sorted(a.root.glob(pattern)):
            if (path.parent/"case.json").is_file():
                data[str(path.relative_to(a.root))]=dict(cohort="think_replay",**frozen_overlap(load(path)))
    write(a.out,data)


if __name__=="__main__":
    main()
