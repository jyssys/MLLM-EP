"""Measure an injected delay without calling it a natural communication cost."""

import argparse
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import greedy
from ..sd_pdv_phase4.region import arrival_key, prompt_key
from .account import MS, examine, read
from .compare import cluster_interval, dist, gpu_set
from .evidence import csv_out, dump


def analyze(arm):
    observer=read(arm.parent/"phase6_observer.json")
    data,_,errors=examine(arm)
    summaries,rows=[],[]
    for group in data:
        path=Path(group["source"])
        current=read(path)
        before,after=(read(path.with_name(path.name.removesuffix("_1.json")+f"_{i}.json")) for i in (0,2))
        matched=all(len({key(d) for d in (before,current,after)})==1 for key in (prompt_key,arrival_key))
        tokens=all(greedy(d,current)["exact"]==current["summary"]["offered"] for d in (before,after))
        base=dict(evidence="CAUSAL_SENSITIVITY_DIAGNOSTIC",source=str(path),
                  nominal_delay_us=observer["delay_us"],workload=group["workload"],k=group["k"],
                  qps=group["qps"],layout=group["layout"],matched=matched,tokens_equal=tokens,
                  gate=group["gate"],trace_errors=errors)
        detail=[]
        for a,b,p,s in zip(before["rows"],after["rows"],current["rows"],group["rows"],strict=True):
            if not (s["matched"] and matched and all(x["status"]=="OK" for x in (a,b,p))):
                continue
            ap,bp,pp=[(x["done"]-x["scheduled"])*1000 for x in (a,b,p)]
            delay=(s["e2e"].get("injected_delay",0)+s["e2e"].get("initial_injected_delay",0))/MS
            detail.append(dict(source=str(path),workload=group["workload"],nominal_delay_us=observer["delay_us"],
                               id=s["id"],prompt_sha256=s["prompt_sha256"],observed_injection_ms=delay,
                               clean_spread_ms=abs(ap-bp),paired_e2e_delta_ms=pp-(ap+bp)/2))
        estimates=[d["paired_e2e_delta_ms"] for d in detail]
        summaries.append(base | dict(
            offered=current["summary"]["offered"],matched_pairs=len(detail),
            observed_injection_ms=dist(d["observed_injection_ms"] for d in detail),
            paired_e2e_delta_ms=dist(estimates),clean_spread_ms=dist(d["clean_spread_ms"] for d in detail),
            paired_e2e_median_ci95=cluster_interval(estimates,[d["prompt_sha256"] for d in detail])))
        rows.extend(detail)
    return summaries,rows


def compare_routes(mapped,peer):
    reference,_,_=examine(mapped)
    variant,_,_=examine(peer)
    summary,detail=[],[]
    for a,b in zip(reference,variant,strict=True):
        fields=("method","k","layout","workload","qps","prompt_order_sha256","arrival_sha256")
        if any(a[k]!=b[k] for k in fields) or gpu_set(a)!=gpu_set(b):
            raise ValueError("The transport comparison must preserve the deployment and trace.")
        rows=[]
        for x,y in zip(a["rows"],b["rows"],strict=True):
            if not (x["matched"] and y["matched"] and x["prompt_sha256"]==y["prompt_sha256"]):
                continue
            rows.append(dict(id=x["id"],workload=a["workload"],prompt_sha256=x["prompt_sha256"],
                same_tokens=x["output_sha256"]==y["output_sha256"],
                mapped_cpu_block_ms=x["e2e"].get("target_blocking_cpu_copy_or_prior_gpu",0)/MS,
                peer_sender_event_ms=(y["remote_sender_event_wait_ns"]/MS
                                      if "remote_sender_event_wait_ns" in y else None),
                mapped_messages_ms=x["dv_remote_protocol_ns"]/MS,
                peer_messages_ms=y["dv_remote_protocol_ns"]/MS,
                e2e_delta_ms=(y["e2e_ns"]-x["e2e_ns"])/MS))
        valid=(a["gate"]["valid_request_accounting"] and b["gate"]["valid_request_accounting"]
               and len(rows)==len(a["rows"]) and all(r["same_tokens"] for r in rows))
        summary.append(dict(
            workload=a["workload"],qps=a["qps"],pairs=len(rows),
            measurement="QUALIFIED_MATCHED_TRANSPORT" if valid else "DIAGNOSTIC",
            mapped_source=a["source"],peer_source=b["source"],mapped_gate=a["gate"],peer_gate=b["gate"],
            e2e_delta_median_ci95=cluster_interval([r["e2e_delta_ms"] for r in rows],
                                                   [r["prompt_sha256"] for r in rows]),
            **{key:dist(r[key] for r in rows if r[key] is not None) for key in (
                "mapped_cpu_block_ms","peer_sender_event_ms","mapped_messages_ms","peer_messages_ms",
                "e2e_delta_ms")}))
        detail.extend(rows)
    return summary,detail


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",type=Path,action="append")
    p.add_argument("--routes",type=Path,nargs=2,metavar=("MAPPED","PEER"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if bool(a.arm)==bool(a.routes):
        p.error("Select the delay arms or one matched pair of transport routes.")
    summary,rows=[],[]
    if a.routes:
        summary,rows=compare_routes(*a.routes)
    else:
        for arm in a.arm:
            x,y=analyze(arm)
            summary.extend(x)
            rows.extend(y)
    a.out.mkdir(parents=True)
    dump(a.out/"summary.json",summary)
    csv_out(a.out/"matched.csv",rows)


if __name__=="__main__":
    main()
