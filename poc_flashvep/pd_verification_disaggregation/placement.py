"""Separate memory feasibility and empirical screening from held-out evaluation."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
from statistics import mean

from ..pd_tts_salience_workload_reduction.serve import write


def feasible(budget, gen, verifier, capacity=79., overhead=2.):
    roles=("P","D","V","PD","PV","DV","PDV")
    for gpus in combinations_with_replacement(roles,budget):
        used=set("".join(gpus))
        if used!={"P","D","V"}:
            continue
        agg=any("PD" in q for q in gpus)
        split=any((("P" in q) != ("D" in q)) for q in gpus)
        if agg and split:
            continue  # The measured coordinator does not mix routing families.
        demand=[gen*bool({"P","D"}&set(role))+verifier*("V" in role)+overhead
                for role in gpus]
        if max(demand)<=capacity:
            yield dict(layout="/".join(gpus),static_demand_gib=demand)


def validate(screen,held):
    out=[]
    for gpu in (2,3):
        groups=defaultdict(list)
        evals=defaultdict(list)
        for rows,target in ((screen,groups),(held,evals)):
            for r in rows:
                if int(r["gpu_budget"])==gpu and int(r["completed"])>0:
                    target[r["layout"]].append(r)
        candidates=sorted(set(groups)&set(evals))
        if len(candidates)<2:
            continue
        def rank(data,layout):
            return mean(float(r["final_p95_ms"]) for r in data[layout])
        pick=min(candidates,key=lambda l:rank(groups,l))
        best=min(candidates,key=lambda l:rank(evals,l))
        out.append(dict(budget=gpu,choices=candidates,screen_choice=pick,held_best_measured=best,
                        screen_final_ms={k:rank(groups,k) for k in candidates},
                        held_final_ms={k:rank(evals,k) for k in candidates},
                        held_n_starts={k:len(evals[k]) for k in candidates},
                        empirical_latency_regret=rank(evals,pick)/rank(evals,best)-1))
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--8b-index",dest="dense",type=Path,required=True)
    p.add_argument("--30b-index",dest="moe",type=Path,required=True)
    p.add_argument("--prm-index",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.csv.open() as f:
        rows=list(csv.DictReader(f))
    screen=[r for r in rows if float(r["qps"])==1.4 and r["count"]=="32"
            and r["verified"]=="32" and r["overlap"]=="False" and
            ("/matrix" in r["file"] or "pd_v_prm4096/bon4_q" in r["file"])]
    held=[r for r in rows if "/confirm" in r["file"]]
    def gib(path):
        return json.loads(path.read_text())["metadata"]["total_size"]/2**30
    v=gib(a.prm_index)
    footprint={key:{"model_bytes_gib":gib(path),"generator_kv_gib":18.,"v_kv_gib":8.}
               for key,path in (("8b",a.dense),("30b",a.moe))}
    write(a.out,dict(scope="ANALYTICAL_MEMORY_BOUND_AND_EMPIRICAL_PICK",
          memory_model=dict(reserve_gib=2.,gpu_budget_gib=79.,v_weights_gib=v,generator=footprint,
             possible={name:{n:list(feasible(n,rec["model_bytes_gib"]+18.,v+8.))
                              for n in (2,3,4,6,8)} for name,rec in footprint.items()},
             limitations="Checkpoint storage plus fixed buffers. This is not a startup or fragmentation test."),
          latency_pick=validate(screen,held),
          limitations="The screening winner is chosen by final latency alone. This is not an SLO-optimal oracle or a learned scheduler."))


if __name__=="__main__":
    main()
