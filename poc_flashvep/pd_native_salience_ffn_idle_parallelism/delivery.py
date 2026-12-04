"""Separate post-admission delivery and observed no-inflight time."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.profile_b import complement,length, overlap,union
from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write


def stats(v):
    return dict(n=len(v),mean=mean(v) if v else None,
                p50=percentile(v,.5),p95=percentile(v,.95),p99=percentile(v,.99),max=max(v,default=None))


def counters(records):
    result=defaultdict(float)
    for role in records:
        for line in role["lines"]:
            if not any(name in line for name in (
                "nixl","request_queue_time_seconds","request_prefill_time_seconds","request_decode_time_seconds")
            ):
                continue
            match=re.match(r"([^\s{]+)(?:\{[^}]*\})? ([-\d.e+]+)$",line)
            if match and match[1].endswith(("_sum","_count","_total")):
                result[(role["role"],match[1])]+=float(match[2])
    return result


def compute(value):
    queue=[]
    admitted=[]
    first_gap=[]
    later_gap=[]
    record=[]
    bg=[]
    d_open=[]
    foreground_submits=[]
    positive=[]
    for r in value["rows"]:
        p=r.get("p_phase")
        if p and "submit" in p:
            queue.append((p["submit"]-r["scheduled"])*1000)
        if r["status"]!="OK" or not r["lanes"]:
            continue
        d=r["lanes"][0]
        if "d_submit" in d:
            d_open.append((d["d_submit"],r["done"]))
            foreground_submits.append(d["d_submit"])
            if "d_first" in d:
                admitted.append((d["d_first"]-d["d_submit"])*1000)
        t=r["branches"][0]["times"]
        gaps=[b-a for a,b in zip(t,t[1:])]
        if gaps:
            first_gap.append(gaps[0])
            later_gap.extend(g for g in gaps[1:] if g>0)
            positive.extend(
                (r["scheduled"]+a/1000,r["scheduled"]+b/1000,i==0,b-a)
                for i,(a,b) in enumerate(zip(t,t[1:])) if b>a
            )
        record.append(dict(id=r["id"],d_submit=d.get("d_submit"),first_gap=gaps[0] if gaps else None,
                           tpot=(t[-1]-t[0])/(len(t)-1) if len(t)>1 else None,
                           max_gap=max(gaps,default=None),done=r["done"]))
        bg.extend((q["start"],q["end"]) for q in r.get("background",[]) if "end" in q)
    lo=value["zero"]
    hi=max(r["done"] for r in value["rows"])
    d=union(d_open,lo,hi)
    host_quiet=list(complement(d,lo,hi))
    phases=union(bg,lo,hi)
    event_starts=[a for a,_ in phases]
    foreground_submits.sort()
    grouped=defaultdict(list)
    sizes=[item[3] for item in positive]
    tail_threshold=percentile(sizes,.99)
    tail_counts=defaultdict(int)
    for a,b,first,gap in positive:
        j=bisect_left(event_starts,b)-1
        bg_overlap=j>=0 and phases[j][1]>a
        submitted=bisect_left(foreground_submits,b)>bisect_right(foreground_submits,a)
        kind="first_to_second" if first else "later"
        # Exclude boundary events at the first and second token times.
        host_state="background_rpc" if bg_overlap else "other_d_submit" if submitted else "neither"
        grouped[(kind,host_state)].append(gap)
        if gap>=tail_threshold:
            tail_counts[(kind,host_state)]+=1
    inc=counters(value["metrics_after"])
    old=counters(value["metrics_before"])
    deltas={f"{role}:{key}":v-old.get((role,key),0) for (role,key),v in inc.items()
            if v!=old.get((role,key),0)}
    native_envelopes={}
    for role in ("p","d","agg"):
        for what in ("queue","prefill","decode"):
            key=f"{role}:vllm:request_{what}_time_seconds"
            count=deltas.get(key+"_count",0)
            if count:
                native_envelopes.setdefault(role,{})[what]=dict(
                    count=count,mean_ms=1000*deltas.get(key+"_sum",0)/count
                )
    for r in record:
        when=r["d_submit"]
        if when is not None:
            r["other_d_rpcs_at_submit"]=sum(a<when<b for a,b in d_open)
    return dict(rpc_span_ms=1000*(hi-lo),d_no_inflight_ms=1000*length(host_quiet),d_background_http_ms=1000*length(phases),
                background_inside_d_host_quiet_ms=1000*length(overlap(phases,host_quiet)),
                queue=stats(queue),admitted_d_until_first=stats(admitted),first_to_second=stats(first_gap),
                later_positive_gaps=stats(later_gap),
                d_host_quiet_windows_ms=stats([1000*(b-a) for a,b in host_quiet]),
                positive_tbt_p99_threshold_ms=tail_threshold,
                positive_tbt_host_context=[
                    dict(gap_position=k[0],overlap=k[1],at_or_above_arm_p99=tail_counts[k],**stats(v))
                    for k,v in sorted(grouped.items())
                ],
                nixl_prometheus_deltas={k:v for k,v in deltas.items() if "nixl" in k},
                native_scheduler_histogram_means=native_envelopes,per_request=record,
                limitation="Host RPC envelopes are not GPU-exclusive activity. "
                           "NIXL durations may include queueing and transport. "
                           "Native D histograms include optional RPCs. "
                           "Gap overlap is temporal association, not a causal attribution.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    write(a.out,[dict(source=str(f),source_sha=sha(f),**compute(load_gzip(f))) for f in a.raw])


if __name__=="__main__":
    main()
