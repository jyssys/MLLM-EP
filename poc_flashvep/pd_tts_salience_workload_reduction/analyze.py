"""Recalculate client outcomes and separate native scheduler counters from host intervals."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean

from .bench import SLO, summarize
from .quality import load_gzip
from .serve import sha
from ..pd_prefill_acceleration_composability.benchmark import percentile

COUNTERS = {
    "nixl_bytes_transferred_sum", "nixl_xfer_time_seconds_sum", "nixl_xfer_time_seconds_count",
    "nixl_post_time_seconds_sum", "nixl_num_descriptors_sum", "nixl_num_descriptors_count",
    "request_prefill_time_seconds_sum", "request_prefill_time_seconds_count",
    "request_queue_time_seconds_sum", "request_queue_time_seconds_count",
    "prompt_tokens_by_source_total", "prefix_cache_hits_total", "num_preemptions_total",
}


def csv_rows(path, rows):
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,names)
        writer.writeheader()
        writer.writerows(rows)


def counters(snapshots):
    out=defaultdict(float)
    for source in snapshots:
        for line in source["lines"]:
            parts=line.rsplit(maxsplit=1)
            if len(parts)!=2:
                continue
            field,value=parts
            name=field.split("{",1)[0].removeprefix("vllm:")
            if name in COUNTERS:
                label=re.search(r'source="([^"]+)"',field)
                out[(source["role"],name,label.group(1) if label else "")]+=float(value)
    return out


def stages(item):
    result=[]
    for ordinal,lane in enumerate(item["lanes"]):
        role="p" if "p_ready" in lane else None
        if not ordinal and item.get("canonical_p"):
            prefill=item["canonical_p"]
            role="p"
        else:
            prefill=lane
        phase=lane["phase"].get("seed_branch",lane["phase"])
        s=lane["phase"].get("cached_siblings")
        local=dict(emitter=lane["emitter"],planned_active=lane["planned_active"],assigned=lane["assigned"],
                   offset=lane["offset"])
        if phase.get("d_first") is not None:
            local["emit_submit_to_first_ms"]=(phase["d_first"]-phase["d_submit"])*1e3
        if role and "p_ready" in prefill:
            local.update(p_submit_to_ready_ms=(prefill["p_ready"]-prefill["p_submit"])*1e3,
                         p_ready_since_arrival_ms=(prefill["p_ready"]-item["scheduled"])*1e3,
                         exported_entries=prefill["descriptor_entries"])
        if s and s.get("usage"):
            cached=s["usage"].get("prompt_tokens_details") or {}
            local["sibling_cached_tokens"]=cached.get("cached_tokens")
        result.append(local)
    return result


def extract(path,name):
    raw=load_gzip(path)
    rows=raw["rows"]
    config=raw["arms"]
    prior=counters(raw["metrics_before"])
    after=counters(raw["metrics_after"])
    stats=summarize(rows,raw["zero"]) if rows else None
    if not stats:
        if raw["summary"] is not None:
            raise ValueError("Empty raw rows have a saved summary.")
        return dict(arm=name,scope="FAILED_EXECUTION",raw_sha256=sha(path)),[],[],[]
    for key,value in raw["summary"].items():
        if stats[key]!=value:
            raise ValueError(f"Stored {key} disagrees with rows in {name}")
    for r in rows:
        if r["status"]!="OK":
            continue
        if len(r["branches"])!=config["n"] or any(b["index"]!=i for i,b in enumerate(r["branches"])):
            raise ValueError("Branch indices are missing or duplicated.")
        seeds=[b["seed"] for b in r["branches"]]
        if seeds!=list(range(seeds[0],seeds[0]+len(seeds))):
            raise ValueError("Branch seeds do not align by global index.")
        for b in r["branches"]:
            if len(b["times"])!=len(b["token_ids"]) or b["times"]!=sorted(b["times"]):
                raise ValueError("Broken token timeline.")
    counter_rows=[dict(arm=name,role=role,name=metric,source=group,
                       delta=v-prior.get((role,metric,group),0))
                  for (role,metric,group),v in sorted(after.items())]
    if any(r["delta"] < -1e-6 for r in counter_rows):
        raise ValueError(f"Engine counter reset during {name}")
    branch_rows,req_rows,lane_rows=[],[],[]
    for row in rows:
        ident=row["id"]
        values=dict(arm=name,id=ident,task=row["task"],status=row["status"],
                    scheduled_ms=(row["scheduled"]-raw["zero"])*1e3,input_tokens=row["input_tokens"],
                    original_input_tokens=row["original_input_tokens"],prompt_sha256=row["prompt_sha256"])
        if row["status"]!="OK":
            req_rows.append(values)
            continue
        branches=row["branches"]
        ttft=min(b["times"][0] for b in branches)
        last=max(b["completion_ms"] for b in branches)
        worst_gap=0
        worst_tpot=0
        for b in branches:
            times=b["times"]
            gap=max((y-x for x,y in zip(times,times[1:]) if y>x),default=0)
            tpot=(times[-1]-times[0])/(len(times)-1) if len(times)>1 else None
            worst_gap=max(worst_gap,gap)
            worst_tpot=max(worst_tpot,tpot or 0)
            branch_rows.append(dict(arm=name,id=ident,task=row["task"],branch=b["index"],seed=b["seed"],
                                    output_tokens=len(times),finish_reason=b["finish_reason"],first_ms=times[0],
                                    last_ms=b["completion_ms"],max_tbt_ms=gap,tpot_ms=tpot))
        decode=worst_gap<=SLO["tbt_ms"] and worst_tpot<=SLO["tpot_ms"]
        final=row.get("final_ms",last)
        values.update(ttft_ms=ttft,all_ms=last,final_ms=final,output_tokens=sum(len(b["times"]) for b in branches),
                      ttft_pass=ttft<=SLO["ttft_ms"],decode_pass=decode,final_pass=final<=SLO["final_ms"],
                      max_tbt_ms=worst_gap,max_tpot_ms=worst_tpot)
        req_rows.append(values)
        lane_rows.extend(dict(arm=name,id=ident,**rec) for rec in stages(row))
    sub=lambda metric,p:stats[metric][p]
    export=sum(r["delta"] for r in counter_rows if r["name"]=="nixl_bytes_transferred_sum") if any(
        r["name"]=="nixl_bytes_transferred_sum" for r in counter_rows) else None
    overview=dict(arm=name,scope=raw["label"],raw_sha256=sha(path),manifest_sha256=raw["manifest_sha256"],
                  runtime_sha256=raw["server_plan_sha256"],n=config["n"],width=config["width"],
                  input_mean=mean(r["input_tokens"] for r in rows),fixed=config["fixed"],
                  offered=stats["offered"], completed=stats["completed"],qps=stats["offered_qps_realized"],
                  duration_s=stats["duration_s"],output_tokens=stats["output_tokens"],
                  censored=stats["cap_finish_branches"] if not config["fixed"] else 0,
                  decode_pass=stats["decode_pass"],joint_pass=stats["joint_pass"],
                  raw_tok_s=stats["output_tok_s"],joint_req_s=stats["joint_req_s"],
                  joint_tok_s=stats["joint_output_tok_s"],ttft50_ms=sub("ttft_ms","p50"),
                  ttft95_ms=sub("ttft_ms","p95"),ttft99_ms=sub("ttft_ms","p99"),
                  final50_ms=sub("time_to_vote_ms","p50"),final95_ms=sub("time_to_vote_ms","p95"),
                  final99_ms=sub("time_to_vote_ms","p99"),tpot95_ms=sub("tpot_ms","p95"),
                  tbt99_ms=sub("tbt_ms","p99"),max_tbt_ms=stats["tbt_ms"]["max"],
                  connector_bytes=export)
    for k in ("p_submit_to_ready_ms","emit_submit_to_first_ms","sibling_cached_tokens"):
        samples=[r[k] for r in lane_rows if r.get(k) is not None]
        overview[f"{k}_count"]=len(samples)
        overview[f"{k}_p50"]=percentile(samples,.5)
        overview[f"{k}_p95"]=percentile(samples,.95)
    return overview,req_rows,branch_rows,{"counters":counter_rows,"lanes":lane_rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    arms,req,branches,lanes,deltas=[],[],[],[],[]
    for path in a.raw:
        arm=path.parent.name+"/"+path.name.removesuffix(".json.gz")
        stats,rs,bs,aux=extract(path,arm)
        arms.append(stats)
        req.extend(rs)
        branches.extend(bs)
        if aux:
            lanes.extend(aux["lanes"])
            deltas.extend(aux["counters"])
    for name,rows in (("online_arms",arms),("online_requests",req),("online_branches",branches),
                      ("physical_role_counters",deltas),("host_lanes",lanes)):
        csv_rows(a.out/f"{name}.csv",rows)
    (a.out/"online_arms.json").write_text(json.dumps(arms,indent=2)+"\n")
    print(len(arms),"arms;",len(req),"requests;",len(branches),"branches",flush=True)


if __name__=="__main__":
    main()
