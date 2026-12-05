"""Separate positive per-token gaps from per-request extreme-gap exposure."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from ..pd_tts_salience_workload_reduction.profile_b import union
from .probe import load, write


def overlaps(windows,lo,hi):
    if not windows:
        return False
    idx=bisect_left(windows,(hi,-1))-1
    return idx>=0 and windows[idx][1]>lo


def active_at(windows,t):
    k=bisect_right(windows,(t,float("inf")))-1
    return k>=0 and windows[k][1]>t


def summarize(data):
    vs=defaultdict(list)
    for r in data["rows"]:
        for e in r["verifications"]:
            if e.get("v_gpu") and "v_submit" in e and "v_ready" in e:
                vs[tuple(e["v_gpu"])].append((e["v_submit"],e["v_ready"]))
    for gpu,events in vs.items():
        vs[gpu]=union(events,min(x[0] for x in events),max(x[1] for x in events))
    counts=defaultdict(int)
    user=[]
    late=[]
    for r in data["rows"]:
        if r["status"]!="OK":
            counts["failed_requests"]+=1
            continue
        gen={g["id"]:tuple(g.get("d_gpu") or []) for g in r["generations"] if "id" in g}
        flags=[]
        tpot=[]
        for b in r["branches"]:
            t=b["times"]
            if len(t)>1:
                tpot.append((t[-1]-t[0])/(len(t)-1)>33.)
            for u,v in zip(t,t[1:]):
                if v<=u:
                    continue
                large=v-u>34.
                absolute=r["scheduled"]
                timeline=vs[gen.get(b.get("group"),())]
                hit=overlaps(timeline,absolute+u/1e3,absolute+v/1e3)
                started_during_v=active_at(timeline,absolute+u/1e3)
                counts["positive_gaps"]+=1
                counts["overlap_same_gpu_v_rpc"]+=hit
                counts["gaps_started_during_same_gpu_v_rpc"]+=started_during_v
                if large:
                    counts["gaps_gt_34"]+=1
                    counts["gaps_gt_1s"]+=v-u>1000.
                    counts["gt_34_overlap_same_gpu_v_rpc"]+=hit
                    counts["gt_34_started_during_same_gpu_v_rpc"]+=started_during_v
                    late.append(dict(gpu=gen.get(b.get("group"),()), ended=absolute+v/1e3,
                                     duration_ms=v-u, request=r["id"]))
                flags.append(large)
        tt=any(tpot)
        tb=any(flags)
        counts[f"requests_tpot_bad_{int(tt)}_tbt_bad_{int(tb)}"]+=1
        user.append(dict(id=r["id"],positive=len(flags),large=sum(flags),branches=len(r["branches"]),
                         tpot_failure=tt,tbt_failure=tb))
    p=counts["gaps_gt_34"]/max(1,counts["positive_gaps"])
    endings=sorted(late,key=lambda x:x["ended"])
    endpoints=[x["ended"] for x in endings]
    pulse=[(g,h) for g,h in data.get("client_pulses",[]) if h-g>=.010]
    nearby=0
    for x in endings:
        a=bisect_left(endpoints,x["ended"]-.004)
        b=bisect_left(endpoints,x["ended"]+.004)
        nearby+=bool(x["gpu"]) and any(y["gpu"] and x["gpu"]!=y["gpu"] for y in endings[a:b])
    return dict(counts=dict(counts),observed_gap_failure=p,
                observed_request_tbt_failure=mean(x["tbt_failure"] for x in user) if user else None,
                independence_null_request_tbt_failure=mean(1-(1-p)**x["positive"] for x in user) if user else None,
                endings_with_other_gpu_nearby_4ms=nearby, late_ending_examples=endings[:20], rows=user,
                client_pulses_gt_10ms=len(pulse),
                tails_overlapping_client_pulse=sum(overlaps(pulse,x["ended"]-x["duration_ms"]/1e3,x["ended"])
                                                   for x in endings),
                limitation="Same-GPU V RPC overlap or activity at gap start is not proof of kernel interference. "
                           "IID risk is a reference, not a fit.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paths=sorted(a.root.glob("held3_*/*/beam*.json.gz"))+sorted(a.root.glob("followup3_*/*/*.json.gz"))
    paths+=sorted(a.root.glob("pin_3g_345/*/pin_v*.json.gz"))
    paths+=sorted(a.root.glob("pin_3g_345/*/diagnose_client*.json.gz"))
    paths+=sorted(a.root.glob("pin_repeat_*/*/on_d*.json.gz"))
    paths+=sorted(a.root.glob("scale_warm4_*/*/beam_q25.json.gz"))
    paths+=sorted(a.root.glob("scale_warm8/*/beam*.json.gz"))
    paths+=sorted(a.root.glob("floor3_*/*/beam_floor.json.gz"))
    result={}
    for path in paths:
        result[str(path.relative_to(a.root))]=summarize(load(path))
    write(a.out,result)


if __name__=="__main__":
    main()
