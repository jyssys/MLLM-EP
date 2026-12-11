"""Summarize matched physical edge costs separately from whole host receipts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import read,write
from .evaluation import csv_write


def stat(values):
    if not values:
        return None
    return {"mean":float(np.mean(values))} | {
        name:float(x) for name,x in zip(("p50","p95","p99"),
                                        np.quantile(values,(.50,.95,.99)),strict=True)}


def paired_ci(rows,key):
    by=defaultdict(list)
    for r in rows:
        v=key(r)
        if v is not None:
            by[r["document_hash"]].append(v)
    allv=list(by.values())
    if len(allv)<5:
        return None
    rng=np.random.default_rng(7611)
    draw=[np.median([v for j in rng.integers(0,len(allv),len(allv)) for v in allv[j]])
          for _ in range(2000)]
    return np.quantile(draw,(.025,.975)).tolist()


def records(physical):
    table=[]
    for path in physical:
        r=read(path)
        req=r["requests"]
        valid=[x for x in req if x["kv_exposed_ms"] is not None and x["kv_exposed_ms"]>0]
        edge=r["edges"]
        key=lambda a:a["identified_ms"]/a["kv_exposed_ms"] if a["kv_exposed_ms"] else None
        row=dict(file=str(path),method=r["method"],k=r["k"],workload=r["workload"],qps=r["qps"],
                 evidence=r["evidence"],matching=r["matching"],matched_requests=len(req),
                 matched_cycles=r["complete_matched_cycles"],coverage=stat([a["coverage"] for a in req]),
                 local_residual=r["local"].get("unclassified_fraction"),
                 remote_residual=r["remote"].get("unclassified_fraction"),
                 peer_copy_present=r["remote"]["peer_copy_present"],
                 identified_gt_kv=sum(a["identified_ms"]>a["kv_exposed_ms"] for a in valid),
                 remote_only_identified_gt_kv=sum(a.get("remote_only_identified_ms",0)>a["kv_exposed_ms"]
                                                  for a in valid),
                 paired_ratio=stat([key(a) for a in valid]),
                 paired_ratio_ci95=paired_ci(valid,key),
                 paired_extra_gap_ci95=paired_ci(req,lambda a:a["pair_gap_difference_ms"]),
                 rejection_counts=r["rejected"],
                 output=stat([x["output"] for x in req]),
                 identified_share_of_e2e=stat([x["identified_ms"]/x["remote_e2e_ms"] for x in req]))
        only=[x for x in valid if "remote_only_identified_ms" in x]
        row["remote_only_ratio"]=stat([x["remote_only_identified_ms"]/x["kv_exposed_ms"] for x in only])
        row["remote_only_ratio_ci95"]=paired_ci(only,lambda a:a["remote_only_identified_ms"]/a["kv_exposed_ms"])
        row["remote_only_identified_share_of_e2e"]=stat([
             x["remote_only_identified_ms"]/x["remote_e2e_ms"] for x in req if "remote_only_identified_ms" in x])
        row["request_only_count"]=len(r.get("request_only",()))
        row["request_only_evidence"]=r.get("request_only_evidence")
        row.update({f"request_only_{k}":v for k,v in r.get("request_only_stats",{}).items()})
        row.update(r["observed_request_stats"])
        for arm in ("local","remote"):
            for name in ("v_to_d","d_to_v"):
                row[f"{arm}_{name}_gap_ms"]=stat([x[arm][name]["gap_ns"]/1e6 for x in edge])
                row[f"{arm}_{name}_common_gpu_ms"]=stat([x[arm][name]["common_gpu_ns"]/1e6 for x in edge])
                row[f"{arm}_{name}_extra_remote_ms"]=stat([x[arm][name]["identified_remote_ns"]/1e6
                                                          for x in edge])
            for k in ("v_kernel_ns","d_kernel_ns"):
                row[f"{arm}_{k.removesuffix('_ns')}_ms"]=stat([x[arm][k]/1e6 for x in edge])
        table.append(row)
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical",type=Path,nargs="+",required=True)
    p.add_argument("--narrow",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    q=records(a.physical)
    prior=[r for r in read(a.narrow) if r["observation"]=="QUALIFIED_PAIRED_HOST"]
    write(a.out/"track_a_summary.json",dict(physical=q,
         narrow_prior=[{k:r[k] for k in ("case","workload","method","k","qps","paired","pv_output",
                                        "kv_ms","protocol_ms","target_blocking_copy_or_prior_gpu_ms",
                                        "generation_protocol_fraction","e2e_protocol_fraction")}
                       for r in prior],
         scope="Matched physical edge sums are partial. A noncommon gap ceiling is not added communication."))
    rows=[]
    for item in q:
        row={k:v for k,v in item.items() if not isinstance(v,dict)}
        for k,v in item.items():
            if isinstance(v,dict) and "p50" in v:
                row.update({k+"_"+p:x for p,x in v.items()})
        rows.append(row)
    csv_write(a.out/"communication_crossover.csv",rows)
    intervals=[]
    requests=[]
    for path in a.physical:
        r=read(path)
        meta=dict(file=str(path),method=r["method"],k=r["k"],workload=r["workload"],
                  qps=r["qps"],evidence=r["evidence"])
        for x in r["edges"]:
            for which in ("local","remote"):
                event=x[which]
                intervals.append(meta | dict(
                    ordinal=x["ordinal"],role=which,position=event.get("context_position"),
                    progress=event.get("committed_progress"),v_kernel_ms=event["v_kernel_ns"]/1e6,
                    d_kernel_ms=event["d_kernel_ns"]/1e6,
                    v_d_gap_ms=event["v_to_d"]["gap_ns"]/1e6,
                    d_v_gap_ms=event["d_to_v"]["gap_ns"]/1e6,
                    a3_v_d_ms=event["v_to_d"]["identified_remote_ns"]/1e6,
                    a3_d_v_ms=event["d_to_v"]["identified_remote_ns"]/1e6,
                    common_v_d_ms=event["v_to_d"]["common_gpu_ns"]/1e6,
                    common_d_v_ms=event["d_to_v"]["common_gpu_ns"]/1e6))
        for x in r["requests"]:
            requests.append(meta|dict(pair_scope="MATCHED_PHYSICAL_EDGES")|
                            {k:v for k,v in x.items() if k not in {"prompt","document_hash"}})
        for x in r.get("request_only",()):
            requests.append(meta|dict(pair_scope=r["request_only_evidence"])|
                            {k:v for k,v in x.items() if k not in {"prompt","document_hash"}})
    csv_write(a.out/"physical_edge_pairs.csv",intervals)
    csv_write(a.out/"communication_requests.csv",requests)
    print("Paired physical cases:",len(q),flush=True)


if __name__=="__main__":
    main()
