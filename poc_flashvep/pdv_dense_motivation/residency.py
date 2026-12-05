"""Compare verification routes while all worker replicas remain resident."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from .paired import boot, complete_warm


def ratio(a,b):
    return a/b if a is not None and b else None


def active_verifiers(rows):
    """Match verification routing on exactly the same resident Worker pool."""
    groups=defaultdict(dict)
    for r in rows:
        scope=(r["experiment"]=="m5_four_gpu" and r["case"]=="two_gen_two_ver"
               or r["experiment"]=="m5_replica_resident_confirm"
               or r["experiment"]=="m1_scale4_allocation_screen" and r["case"]=="hybrid_2g2v")
        if (not scope or r["scope"]!="LIVE_DENSE_POLICY" or r["verify_every"]!=1
                or r["budget"]!=4 or r["native_worker_counts"].get("v")!=2):
            continue
        count=1 if r["arm"].endswith("_one_active_v") else 2
        key=(r["experiment"],r["case"],r["trace_key"],r["ready_sha256"])
        if count in groups[key]:
            raise ValueError(f"Duplicate active-verifier Arm: {key}, {count}")
        groups[key][count]=r
    out=[]
    for (experiment,case,trace,ready),arms in groups.items():
        if set(arms)!={1,2}:
            continue
        cells={}
        for active,r in arms.items():
            service=r["native"].get("v",{}).get("wall_histograms",{}).get("queue",{})
            d30=next(x for x in r["deadlines"] if x["deadline_s"]==30)
            d=next(x for x in r["deadlines"] if x["deadline_s"]==60)
            cells[active]=dict(path=r["path"],sha256=r["sha256"],offered=r["count"],completed=r["complete"],
                               correct=r["correct"],v_workers=r["observed_verifier_workers"],
                               v_gpu_setting=r["selected_verifier_gpu"],warm=complete_warm(r),
                               jit_warnings=len(r["warm"]["jit_in_measurement"]),
                               verified_by_30=d30["valid_verified"],
                               correct_verified_goodput_30=d30["correct_verified_goodput"],
                               verified_by_60=d["valid_verified"],correct_verified_goodput_60=d["correct_verified_goodput"],
                               final_p95_ms=r["final_ms"]["p95"],tbt_p99_ms=r["tbt_ms"]["p99"],
                               v_sequence_queue_mean_ms=service.get("mean_ms"),
                               generator_sequence_queue_mean_ms=r["native"].get("agg",{}).get(
                                   "wall_histograms",{}).get("queue",{}).get("mean_ms"),
                               maximum_unsettled=r["backlog"]["peak_unsettled"],
                               native_preemptions={k:w["native_preemptions"] for k,w in r["native"].items()},
                               g_tokens=r["workload"]["generation_tokens"],v_scorings=r["workload"]["v_candidate_scorings"],
                               v_input_tokens=r["workload"]["v_input_tokens"])
        metrics=("correct_verified_goodput_30","correct_verified_goodput_60","final_p95_ms",
                 "tbt_p99_ms","v_sequence_queue_mean_ms")
        effects={k:ratio(cells[2][k],cells[1][k]) for k in metrics}
        routed=all(len(c["v_workers"])==n for n,c in cells.items())
        out.append(dict(experiment=experiment,case=case,trace_key=trace,ready_sha256=ready,
                        qps=arms[1]["qps"],count=arms[1]["count"],start_epoch=arms[1]["startup_epoch"],
                        atoms=cells,two_over_one=effects,
                        qualified_warm=all(c["warm"] for c in cells.values()),
                        verified_routing=routed,same_residency=True,
                        evidence="MEASURED_ONLINE_ROUTING_CONTROL" if routed else "DIAGNOSTIC"))
    return out


def compare(rows):
    live=defaultdict(dict)
    frozen=defaultdict(dict)
    for r in rows:
        name=r["experiment"]
        if not name.startswith(("controlled_v_placement_","control_vroute_")):
            continue
        if r["scope"]=="FIXED_REPLAY":
            entry=r["arm"].split("_")
            if len(entry)!=3 or not r["fixed_work"]:
                continue
            _,route,edge=entry
            frozen[name,edge][route]=r
        else:
            route=r["arm"].split("_")[0]
            live[name,r["trace_key"]][route]=r
    effects=[]
    for (name,trace),arms in live.items():
        if "pv" not in arms:
            continue
        base=arms["pv"]
        for route,r in arms.items():
            if route=="pv":
                continue
            if r["startup_epoch"]!=base["startup_epoch"]:
                raise ValueError("Resident route comparison must hold the same server start.")
            effects.append(dict(experiment=name,trace_key=trace,k=r["verify_every"],qps=r["qps"],
                                route=route,n=r["count"],baseline=base["path"],candidate=r["path"],
                                final_p95_ratio=ratio(r["final_ms"]["p95"],base["final_ms"]["p95"]),
                                tbt_p99_ratio=ratio(r["tbt_ms"]["p99"],base["tbt_ms"]["p99"]),
                                tpot_p95_ratio=ratio(r["tpot_ms"]["p95"],base["tpot_ms"]["p95"]),
                                accuracy_delta=r["accuracy"]-base["accuracy"],
                                complete=[base["complete"],r["complete"]],
                                old_decode=[base["interactive"]["decode_pass"],r["interactive"]["decode_pass"]],
                                gen_token_ratio=ratio(r["workload"]["generation_tokens"],
                                                      base["workload"]["generation_tokens"]),
                                v_prompt_ratio=ratio(r["workload"]["v_input_tokens"],base["workload"]["v_input_tokens"]),
                                warm=all(complete_warm(x) for x in (r,base))))
    sums=[]
    for route in ("dv","dedicated"):
        for k in (1,4):
            m=[x for x in effects if x["n"]>=128 and x["k"]==k and x["route"]==route and x["warm"]]
            if m:
                parts={key:boot([x[key] for x in m if x[key] is not None],median)
                       for key in ("tbt_p99_ratio","tpot_p95_ratio","final_p95_ratio")}
                sums.append(dict(route=route,interval=k,repeats=len(m),ratios=parts,
                                 mean_observed_accuracy_delta=mean(x["accuracy_delta"] for x in m)))
    replays=[]
    replay_pairs=[]
    for (name,edge),arms in frozen.items():
        work=[r["fixed_work"] for r in arms.values()]
        sources={r["source_trace_sha256"] for r in arms.values()}
        b=arms.get("pv")
        replays.append(dict(experiment=name,feedback_edges=edge,measured=list(arms),
                            same_native_work=len(work)>1 and len(sources)==1 and all(x==work[0] for x in work),
                            routes={k:dict(path=r["path"],completed=r["complete"],offered=r["count"],
                                           final_p95_ms=r["final_ms"]["p95"],tbt_p99_ms=r["tbt_ms"]["p99"],
                                           final_ratio_vs_p=(ratio(r["final_ms"]["p95"],b["final_ms"]["p95"])
                                                             if b else None)) for k,r in arms.items()}))
    for name in sorted({k[0] for k in frozen}):
        block=frozen.get((name,"blocking"),{})
        free=frozen.get((name,"g-overlap-only"),{})
        routes=sorted(block.keys() & free.keys())
        if not routes:
            continue
        sources=[arms[route] for arms in (block,free) for route in routes]
        matched=(len({r["source_trace_sha256"] for r in sources})==1
                 and all(r["fixed_work"]==sources[0]["fixed_work"] for r in sources)
                 and all(r["complete"]==r["count"] for r in sources)
                 and len({r["startup_epoch"] for r in sources})==1)
        measures={}
        for field,quantile in (("final_ms","p95"),("tbt_ms","p99")):
            costs=[{route:arms[route][field][quantile] for route in routes} for arms in (block,free)]
            winners=[min(x,key=x.get) if all(v is not None for v in x.values()) else None for x in costs]
            measures[field]=dict(blocking=costs[0],feedback_edges_removed=costs[1],winners=winners)
        replay_pairs.append(dict(experiment=name,startup_epoch=sources[0]["startup_epoch"],
                                 exact_work_and_completion=matched,routes=routes,metrics=measures))
    repeat_pairs=[r for r in replay_pairs if r["experiment"].startswith("control_vroute_")
                  and r["exact_work_and_completion"] and len(r["routes"])==3]
    return dict(live_screen_and_repeats=effects,replicated_effects=sums,fixed_replays=replays,
                active_verifier_replica_pairs=active_verifiers(rows),
                fixed_feedback_pairs=replay_pairs,matched_feedback_independent_starts=
                len({r["startup_epoch"] for r in repeat_pairs}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(compare(json.loads(a.runs.read_text())["runs"]),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
