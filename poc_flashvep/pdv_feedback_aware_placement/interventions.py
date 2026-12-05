"""Pair measured interventions without folding the V route or GPU order into one arm."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

def v_route(row):
    if row["v_pinned"] is None:
        return "pooled"
    stages=row["layout"].split(",")
    gpus=list(map(int,row["gpus"].split(",")))
    return stages[gpus.index(row["v_pinned"])]


def collect(rows):
    replay=defaultdict(dict)
    resident=defaultdict(list)
    admission=defaultdict(list)
    for r in rows:
        route=v_route(r)
        parents=str(Path(r["path"]).parent)
        common=(parents,r["gpus"],r["layout"],r["qps"],r["offered"])
        if r["edges"] in ("blocking","alternate","g-overlap-only","unblocked") and r["fixed_work"] is not None:
            if r["edges"] in replay[common+(route,)]:
                raise ValueError(f"Duplicate replay arm: {r['path']}")
            replay[common+(route,)][r["edges"]]=r
        stem=Path(r["path"]).name.removesuffix(".json.gz")
        if route=="dv" and stem in ("on_d","on_d_defer"):
            admission[common].append(r)
        if (route in ("pv","dv","v") and not r["edges"] and not r.get("v_defer_d_active_ms") and
                (stem.startswith("pin_v") or stem in ("dedicated","on_d","on_p"))):
            resident[common].append((route,r))
    matched=[]
    cross=defaultdict(dict)
    for k,arms in sorted(replay.items()):
        complete={"blocking","unblocked"}<=arms.keys() and all(r["completed"]==r["offered"] for r in arms.values())
        equal_work=complete and all(r["fixed_work"]==arms["blocking"]["fixed_work"] for r in arms.values())
        entry=dict(run=k[0],gpus=k[1],layout=k[2],qps=k[3],offered=k[4],v_route=k[5],
                   arms={edge:dict(path=r["path"],final_p95_ms=r["final_p95_ms"],
                                  tbt_p99_ms=r["tbt_p99_ms"],decode_offered=r["decode_offered"],
                                  completed=r["completed"],fixed_work=r["fixed_work"]) for edge,r in arms.items()},
                   fixed_work_equal=equal_work)
        if equal_work:
            b,u=arms["blocking"],arms["unblocked"]
            inputs=lambda r:(r["trace_sha256"],r["frozen_source_sha256"],r["warm_source_sha256"])
            same_input=all(inputs(r)==inputs(b) for r in arms.values())
            entry.update(p95_unblocked_over_blocking=u["final_p95_ms"]/b["final_p95_ms"],
                         same_native_start=all(r["server_started_epoch"]==b["server_started_epoch"]
                                               for r in arms.values()),
                         same_arrival_and_source=same_input,
                         strict_decode_flip=(b["decode_rate"]>=.95)!=(u["decode_rate"]>=.95))
            if "alternate" in arms:
                entry["p95_alternate_over_blocking"]=arms["alternate"]["final_p95_ms"]/b["final_p95_ms"]
            if "g-overlap-only" in arms:
                entry["p95_g_only_over_blocking"]=arms["g-overlap-only"]["final_p95_ms"]/b["final_p95_ms"]
            if k[0].startswith(("feedback_replay4_","feedback_think_replay4_","feedback_density4_")) and same_input and entry["same_native_start"]:
                alignment=(k[1],k[3],b["verifier"],b["trace_sha256"],b["frozen_source_sha256"],b["warm_source_sha256"])
                cross[alignment][k[2]]=arms
        matched.append(entry)
    crossover=[]
    for (gpus,qps,verifier,*_),options in sorted(cross.items()):
        ref=next(iter(options.values()))["blocking"]
        if len(options)<2 or not all(arms["blocking"]["fixed_work"]==ref["fixed_work"] for arms in options.values()):
            continue
        modes=[edge for edge in ("blocking","alternate","unblocked") if all(edge in a for a in options.values())]
        winners={m:min(options,key=lambda layout:options[layout][m]["final_p95_ms"]) for m in modes}
        crossover.append(dict(gpus=gpus,qps=qps,verifier=verifier,offered=ref["offered"],
                              blocking_fastest=winners["blocking"],unblocked_fastest=winners["unblocked"],
                              final_p95_rank_flip=winners["blocking"]!=winners["unblocked"],
                              mode_order=modes,fastest_by_mode=winners,
                              layouts={l:dict(paths=[arms[m]["path"] for m in modes],
                                              p95_ms=[arms[m]["final_p95_ms"] for m in modes],
                                              decode_offered=[arms[m]["decode_offered"] for m in modes])
                                       for l,arms in options.items()}))
    routed=[]
    for k,group in sorted(resident.items()):
        by_route=defaultdict(list)
        for route,r in group:
            by_route[route].append(
                dict(path=r["path"],final_p95_ms=r["final_p95_ms"],ttft_p95_ms=r["ttft_p95_ms"],
                     tbt_p99_ms=r["tbt_p99_ms"],decode_offered=r["decode_offered"],completed=r["completed"],
                     v_http_p95_ms=r["characterization"]["v_rpc_ms"]["p95"]))
        ratio=None
        v,dv=by_route.get("v"),by_route.get("dv")
        if v and dv and all(r["completed"]==k[4] and r["v_http_p95_ms"] is not None for r in v+dv):
            ratio={name:mean(r[name] for r in dv)/mean(r[name] for r in v)
                   for name in ("final_p95_ms","v_http_p95_ms")}
        routed.append(dict(run=k[0],gpus=k[1],layout=k[2],qps=k[3],offered=k[4],arms=by_route,
                           dv_over_v=ratio,independent_starts=len({r["server_started_epoch"] for _,r in group})))
    return dict(fixed_submitted_work_replay=matched,matched_replay_crossover=crossover,resident_live_search=routed,
                v_admission=[dict(run=k[0],arms=[dict(path=r["path"],budget_ms=r["v_defer_d_active_ms"],
                                    final_p95_ms=r["final_p95_ms"],decode_offered=r["decode_offered"],
                                    tbt_p99_ms=r["tbt_p99_ms"],v_http_p95_ms=r["characterization"]["v_rpc_ms"]["p95"],
                                    gate_wait_ms=r["characterization"]["v_gate_wait_ms"],
                                    gate_observations=r["characterization"]["v_gate_observations"],
                                    issued_while_d_active=r["characterization"]["v_gate_dispatched_while_d_active"])
                                    for r in rs]) for k,rs in sorted(admission.items())],
                replay_limit="Controls submitted tokens and requests, not batch efficiency or GPU-seconds.",
                resident_limit="Same residency within a start. No causal separation of HBM, kernel and context timing.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:
        json.dump(collect(json.loads(a.runs.read_text())),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
