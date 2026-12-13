"""Compare exact full token sequences and build a named candidate gate."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..sd_pdv_phase7.candidate_registry import physical_plan
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase9.evaluation import correctness


def evaluate(reference, candidate):
    bases, base = physical_plan(reference.parent/"plan.json")
    n,p = physical_plan(candidate.parent/"plan.json")
    if base["method"]!="ar":
        raise ValueError("No Target-only reference.")
    target=lambda plan: [worker for worker in plan["servers"] if worker["role"] in {"agg","d"}]
    bt = {w.get("target_tp",1) for w in target(base)}
    tp = {w.get("target_tp",1) for w in target(p)}
    if len(tp)!=1 or tp!=bt:
        raise ValueError("The Target TP degree differs from the AR reference.")
    # A shared Draft GPU is not in the native Target plan.
    active=set()
    for w in p["servers"]:
        active.update(map(int,w.get("target_physical_gpus",[w["gpu"]])))
        if w.get("draft_physical_gpu") is not None:
            active.add(int(w["draft_physical_gpu"]))
        if w.get("draft_actor_gpu") is not None:
            active.add(int(w["draft_actor_gpu"]))
    if p["layout"] in {"pv_tp2_d","pv_tp4_d"} and len(active)==n:
        n = n+1
    else:
        n=max(n,len(active))
    r = correctness(reference,candidate,same_arrival=True)
    return r | dict(status="QUALIFIED_SAME_TP_GREEDY" if r["qualified"] else "HOLD_CORRECTNESS",
                    method=p["method"],k=p["k"],layout=p["layout"],budget=n,
                    ar_budget=bases,target_tp=next(iter(tp)),workload=read(candidate)["workload"])


def gates(prior_registry, new_receipts):
    rows=defaultdict(list)
    for r in prior_registry:
        if r["scope"] in {"QUALIFIED_SAME_TP_GREEDY","HOLD_RUNTIME_CORRECTNESS"}:
            rows[r["method"],r["k"],r["budget"],r["name"]].append(
                r["scope"]=="QUALIFIED_SAME_TP_GREEDY")
    for r in new_receipts:
        rows[r["method"],r["k"],r["budget"],r["layout"]].append(bool(r["qualified"]))
    # A new small passing sample does not erase a prior long mismatch.
    return {k:all(passes) for k,passes in rows.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cells=[]
    for pair in read(a.pairs):
        reference,candidate=map(Path,(pair["reference"],pair["candidate"]))
        try:
            cells.append(evaluate(reference,candidate))
        except FileNotFoundError:
            cells.append(pair | {"status":"NOT_RUN","qualified":False})
        except ValueError as exc:
            cells.append(pair | {"status":"HOLD_CORRECTNESS","qualified":False,"error":str(exc)})
    write(a.out, cells)
    print("Qualified gates",sum(x["qualified"] for x in cells),"of",len(cells),flush=True)


if __name__ == "__main__":
    main()
