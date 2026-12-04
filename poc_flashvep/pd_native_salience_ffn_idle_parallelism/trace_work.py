"""Attribute executed prompt rows to native lanes and to useful checkpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write
from .analyze_native import qwen3_work


LAYERS,WIDTH,HEAD,DIMS,KV_HEADS,INTERMEDIATE=36,4096,32,128,8,12288
PROJECTION=2*WIDTH*(2*HEAD+2*KV_HEADS)*DIMS
FFN=6*WIDTH*INTERMEDIATE


def estimate(start,count,skipped=0,layers_skipped=0):
    pairs=count*(2*start+count+1)//2
    return LAYERS*(count*(PROJECTION+FFN)+4*HEAD*DIMS*pairs)-skipped*layers_skipped*FFN


def match_tag(row):
    tag=row.get("request_tag")
    if tag:
        return tag
    for lane in row["lanes"]:
        rid=lane.get("engine_response_id")
        if rid and rid.startswith("cmpl-") and rid.endswith("-emit"):
            return rid.removeprefix("cmpl-").removesuffix("-emit")
    raise ValueError("Missing request correlation tag")


def measure(bundle,p_trace,d_trace,p_layers,d_layers):
    rows={match_tag(row):row for row in bundle["rows"] if row["status"]=="OK"}
    work=defaultdict(lambda: defaultdict(int))
    detail=defaultdict(list)
    d_fg_gaps=[]
    batches=defaultdict(list)
    for role,path,layers in (("p",p_trace,p_layers),("d",d_trace,d_layers)):
        for line in path.open():
            ev=json.loads(line)
            prompt_roles=set()
            for r in ev["rows"]:
                ident=r["id"]
                tag=next((tag for tag in rows if f"cmpl-{tag}-" in ident),None)
                if tag is None:
                    continue
                count=r["prompt_rows"]
                start=r["start"]
                nskip=r["skipped_rows"]
                is_bg=role=="d" and f"{tag}-bg" in ident
                lane="d_background" if is_bg else role
                if count:
                    prompt_roles.add(lane)
                    work[tag][lane+"_rows"]+=count
                    work[tag][lane+"_omitted_ffn_rows"]+=nskip*layers
                    work[tag][lane+"_flops"]+=estimate(start,count,nskip,layers)
                if is_bg and count:
                    reusable=rows[tag].get("reused_d_tokens",0)
                    rcount=max(0,min(count,reusable-start))
                    work[tag]["d_retained_forward_rows"]+=rcount
                    work[tag]["d_unretained_forward_rows"]+=count-rcount
                if role=="d" and not is_bg:
                    detail[tag].append((ev["before_ns"],ev["after_ns"],count))
            for lane in prompt_roles:
                batches[lane].append((len(ev["rows"]),ev["tokens"],ev.get("stream_enclosure_ms")))

    result=[]
    client_bad=[]
    for key,row in rows.items():
        st=work[key]
        st["id"]=row["id"]
        st["full_reference_flops"]=qwen3_work(row["input_tokens"])[0]
        bg_outputs=detail[key]
        for (l,r,ln),(l2,r2,ln2) in zip(bg_outputs,bg_outputs[1:]):
            if not ln2:
                d_fg_gaps.append((r2-r)/1e6)
        ts=row["branches"][0]["times"]
        client_gaps=[b-a for a,b in zip(ts,ts[1:]) if b>a]
        if any(x>34 for x in client_gaps):
            client_bad.append(dict(id=row["id"],max_client_visible_ms=max(client_gaps),
                                   d_host_enclosure_max_ms=max(
                                       ((b[1]-a[1])/1e6 for a,b in zip(bg_outputs,bg_outputs[1:]) if not b[2]),
                                       default=None)))
        result.append(dict(st))
    names={k for row in result for k,val in row.items() if isinstance(val,int)}
    sums={key:sum(row.get(key,0) for row in result) for key in sorted(names)}
    def extent(data):
        return dict(p50=percentile(data,.50),p95=percentile(data,.95),
                    max=max(data,default=None))
    geometry={lane:dict(steps=len(events),scheduled_requests=extent([x[0] for x in events]),
                        scheduled_token_rows=extent([x[1] for x in events]),
                        stream_enclosure_ms=extent([x[2] for x in events if x[2] is not None]))
              for lane,events in batches.items()}
    return dict(scope="EXERCISED_NATIVE_ROWS_AND_STRUCTURAL_FLOPS",totals=sums,requests=result,
                prompt_step_geometry=geometry,
                d_nonprefill_host_step_gap_ms=dict(p95=percentile(d_fg_gaps,.95),
                                                  p99=percentile(d_fg_gaps,.99)),
                client_tbt_gt_34_ms=client_bad,
                limitation="FLOPs are evaluated on observed rows, not hardware counters. "
                           "Geometry counts the whole native batch for a step with matched prompt rows. "
                           "Overlapping step enclosures are not additive or kernel-exclusive. "
                           "D host step intervals are not client-token delivery timestamps.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--p-trace",type=Path,required=True)
    p.add_argument("--d-trace",type=Path,required=True)
    p.add_argument("--p-layers",type=int,default=0)
    p.add_argument("--d-layers",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    analysis=measure(load_gzip(a.input),a.p_trace,a.d_trace,a.p_layers,a.d_layers)
    analysis.update(client_sha=sha(a.input),p_trace_sha=sha(a.p_trace),d_trace_sha=sha(a.d_trace))
    write(a.out,analysis)


if __name__=="__main__":
    main()
