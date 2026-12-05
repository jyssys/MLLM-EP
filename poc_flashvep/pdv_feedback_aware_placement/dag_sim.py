"""Compare dependency-blind and DAG-aware host-cost simulations on fixed replay."""
import argparse
from collections import defaultdict
import heapq
from itertools import product
import json
from math import log, log1p
from pathlib import Path
from statistics import mean, median

import numpy as np

from .optimizer import ridge
from .probe import load, write
from .replay import completed_searches, recipe
from .summarize import ready_for


def feature(role, tokens, additional):
    if role=="g":
        return [log1p(tokens),log1p(additional)]
    return [log1p(tokens),log1p(additional),log1p(tokens/max(1,additional))]


def fit_cost(data):
    by=defaultdict(list)
    for d in data:
        for row in d["rows"]:
            if row["status"]!="OK":
                continue
            for e in row["generations"]:
                if e.get("output_lengths"):
                    by["g"].append((feature("g",e["input_tokens"],e["output_lengths"][0]),
                                    e["ended"]-e["started"]))
            for e in row["verifications"]:
                by["v"].append((feature("v",sum(e["input_tokens"]),len(e["input_tokens"])),
                                e["v_ready"]-e["v_submit"]))
    fits={k:ridge([x for x,_ in z],[log(max(.0001,y)) for _,y in z]) for k,z in by.items()}
    return (lambda r,t,n: max(.0001,float(np.exp(fits[r](feature(r,t,n)))))), {k:len(z) for k,z in by.items()}


def graph(row, edges, service):
    nodes={}
    for k,e in recipe(row,edges).items():
        p=tuple(e["parents"])
        if e["phase"]=="generation":
            work=[]
            for i,length in enumerate(e["output_lengths"]):
                child=f"{k}/job{i}"
                nodes[child]=(p,"g",service("g",e["input_tokens"],length))
                work.append(child)
            nodes[k]=(tuple(work),"host",0.)
        elif e["phase"]=="verification":
            sizes=e["input_tokens"]
            nodes[k]=(p,"v",service("v",sum(sizes),len(sizes)))
        else:
            nodes[k]=(p,"host",0.)
    return nodes


def run_graphs(plans, arrivals, slots):
    """Use role-local FCFS virtual slots and an event heap, not GPU kernels."""
    release=[]
    wait={}
    join_ends={}
    successors=defaultdict(list)
    outstanding=[]
    ends=list(arrivals)
    busy={role:[0.]*n for role,n in slots.items()}
    for i, (nodes,at) in enumerate(zip(plans,arrivals,strict=True)):
        outstanding.append(len(nodes))
        for k,(parents,_,_) in nodes.items():
            wait[i,k]=len(parents)
            if not parents:
                heapq.heappush(release,(at,i,k))
            for p in parents:
                successors[i,p].append(k)
    while release:
        ready,i,k=heapq.heappop(release)
        _,role,work=plans[i][k]
        if role in busy:
            first=heapq.heappop(busy[role])
            end=max(first,ready)+work
            heapq.heappush(busy[role],end)
        else:
            end=ready+work
        outstanding[i]-=1
        ends[i]=max(ends[i],end)
        for child in successors[i,k]:
            wait[i,child]-=1
            ready_key=i,child
            join_ends[ready_key]=max(join_ends.get(ready_key,0.),end)
            if wait[ready_key]==0:
                # A parent that begins later can finish sooner on another role.
                heapq.heappush(release,(join_ends.pop(ready_key),i,child))
    if any(outstanding):
        raise ValueError("Replay graph did not drain.")
    return [end-at for end,at in zip(ends,arrivals,strict=True)]


def rows_for(root, data, cache):
    a=data["settings"]
    source=Path(a["source"])
    found=next((p for n in (3,2) if (p:=root.joinpath(*source.parts[-n:])).is_file()),None)
    if found is None:
        raise FileNotFoundError(source)
    if found not in cache:
        cache[found]=completed_searches(load(found))
    rows=cache[found][a["offset"]:a["offset"]+a["count"]]
    if [r["id"] for r in rows]!=[r["id"] for r in data["rows"]]:
        raise ValueError("Frozen source does not match measured cohort.")
    return rows


def forecast(examples, capacities):
    gs,vs=capacities
    return [float(np.quantile(run_graphs(graphs,arrivals,{"g":ng*gs,"v":nv*vs}),.95))*1000
            for graphs,arrivals,ng,nv in examples]


def simulate(root):
    cal_paths=sorted(root.glob("m1_3g_pd_pd_v_1/replay_*_q*.json.gz"))
    held_paths=[]
    unsuccessful=[]
    for p in sorted(root.glob("feedback_replay4_*/*/*.json.gz")):
        receipt=p.parent/"case.json"
        if receipt.is_file():
            jobs=json.loads(receipt.read_text())["clients"]
            if any(x["name"]==p.name.removesuffix(".json.gz") and x["status"]==0 for x in jobs):
                held_paths.append(p)
            else:
                unsuccessful.append(str(p.relative_to(root)))
    if not cal_paths:
        return dict(evidence="NOT_MEASURED",reason="Missing calibration replay.")
    cal,held=[[load(p) for p in ps] for ps in (cal_paths,held_paths)]
    service,n_events=fit_cost([d for d in cal if d["settings"]["qps"]==.65])
    cache={}
    calibration_ids={r["id"] for d in cal for r in d["rows"]}
    held_ids={r["id"] for d in held for r in d["rows"]}
    if calibration_ids & held_ids:
        raise ValueError("Calibration and held replay questions overlap.")
    def examples(paths, data, model):
        out=[]
        for path,d in zip(paths,data,strict=True):
            cfg=ready_for(path,d["settings"]["ready"])
            layout=json.loads(cfg.read_text())["layout"]
            n_g,n_v=layout.count("pd"),layout.count("v")
            if n_g+n_v!=len(layout) or not n_g or not n_v:
                raise ValueError("The simulation supports only Agg generator and dedicated V pools.")
            edges=d["settings"]["edges"] if model=="DAG" else "unblocked"
            out.append(([graph(r,edges,service) for r in rows_for(root,d,cache)],d["offsets_s"],n_g,n_v))
        return out
    metric=lambda d:d["summary"]["time_to_vote_ms"]["p95"]
    out={}
    for model in ("Phase-only","DAG"):
        train=examples(cal_paths,cal,model)
        def loss(c):
            return mean(abs(log(p/metric(d))) for d,p in zip(cal,forecast(train,c),strict=True))
        slots=min(product((1,2,4,8,16),(1,2,4)),key=loss)
        tests=examples(held_paths,held,model)
        predictions=forecast(tests,slots)
        sensitivity={m:forecast(tests,tuple(m*s for s in slots)) for m in (2,4)}
        cells=[dict(path=str(p.relative_to(root)),predicted_p95_ms=f,measured_p95_ms=metric(d),
                    relative_error=(f/metric(d)-1),complete=d["summary"]["completed"]==d["summary"]["offered"],
                    sensitivity_p95_ms={m:seq[i] for m,seq in sensitivity.items()})
               for i,(p,d,f) in enumerate(zip(held_paths,held,predictions,strict=True)) if metric(d)]
        errors=[abs(x["relative_error"]) for x in cells if x["complete"]]
        out[model]=dict(per_gpu_virtual_g_slots=slots[0],per_gpu_virtual_v_slots=slots[1],
                        calibration_mean_abs_log_error=loss(slots),held_cells=cells,
                        held_median_relative_abs_error=median(errors) if errors else None)
    return dict(evidence="SIMULATED_FROZEN_REPLAY",calibration_paths=[str(p.relative_to(root)) for p in cal_paths],
                calibration_problem_count=len(calibration_ids),held_problem_count=len(held_ids),
                calibration_cost_events=n_events,failed_replay_receipts=unsuccessful,models=out,
                limits="Fixed historical workload prior to replay; not live search inputs. "
                       "2x and 4x lane counts are post-diagnostic sensitivities, not tuned predictions. "
                       "Role-local FCFS virtual lanes do not reproduce batching, GPU-seconds, Cache or SLO.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    write(a.out,simulate(a.root))


if __name__=="__main__":
    main()
