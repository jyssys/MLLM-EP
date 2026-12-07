"""Freeze Native replay and blind evaluation plans from public workload descriptors."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import time

from . import optimizer
from .demand import Workload, qualified
from .placement import from_measurement


FINAL_MANIFESTS=(
    "cap_extended_final", "cap_extended_confirm", "cap_math500_new",
    "aime25_new", "aime26_hold", "amc23_new", "science_hold", "code_hold",
)


def order_of(keys):
    return list(dict.fromkeys(k for k in keys if k is not None))


def validate(cell):
    work=Workload(**cell["workload"])
    budget=work.budget
    if len(cell["gpus"])!=budget or len(set(cell["gpus"]))!=budget:
        raise ValueError("The protocol needs one distinct GPU ID per slot.")
    if not all(ch.isascii() and (ch.isalnum() or ch=="_") for ch in cell["name"]):
        raise ValueError("Use an alphanumeric experiment name with optional underscores.")
    if not cell["name"].startswith(work.pair+"_"):
        raise ValueError("The experiment name must begin with the model pair.")
    if not cell["manifest"].startswith(FINAL_MANIFESTS):
        raise ValueError("Final plans require a reserved manifest.")
    if len(set(cell["seeds"]))!=len(cell["seeds"]) or not cell["seeds"]:
        raise ValueError("Independent launches need unique seed entries.")
    if cell["top_k"] not in (1,3,5) or not 8<=cell["replay_n"]<=96:
        raise ValueError("Unknown replay budget.")
    return work


def predict(bundle,cell,*,rows=None,k=None):
    work=validate(cell)
    return optimizer.choose(bundle,work,tuple(cell["gpus"]),top_k=k or cell["top_k"],
                            candidate_keys=cell.get("domain"),levels=cell.get("levels"),
                            tp_pairs=tuple(map(tuple,cell.get("tp_pairs",[(1,1)]))),
                            replay_rows=rows)


def shortlist(decision,level):
    return order_of([
        *decision["methods"][str(level)]["shortlist"],
        *decision["baselines"]["B6_TriInferStyle"]["shortlist"],
    ])


def replay(bundle,cell):
    decision=predict(bundle,cell)
    chosen=shortlist(decision,cell["proposed_level"])
    view=dict(decision,workload={**decision["workload"],"offered":cell["replay_n"]})
    return dict(decision=decision, replay_keys=chosen, planned_epoch=time(),
                replay_status="PLANNED" if chosen else "NO_SUPPORTED_REPLAY_ARM",
                suite=optimizer.deployment(view,chosen,manifest="cap_replay",
                    port=cell["replay_port"],arrival_seed=cell["replay_seed"],warm=cell.get("warm",32),
                    warm_manifest=cell.get("warm_manifest","cap_warm"),
                    warm_open_loop=cell.get("warm_open_loop",False)) if chosen else None)


def replay_records(rows,cell,allowed,manifest_sha=None):
    """Reject changed input and foreign serving runs; preserve absent measurements."""
    work=validate(cell)
    out={}
    for r in rows:
        if r["experiment"]!=cell["name"]+"_replay":
            continue
        key=from_measurement(r).key
        if key not in allowed:
            raise ValueError("A replay arm was not proposed before measurement.")
        if key in out:
            raise ValueError("Fixed replay budget permits only one native start per short arm.")
        if (r["dataset"]!="cap_replay" or r["count"]!=cell["replay_n"]
                or r["seed"]!=cell["replay_seed"] or tuple(r["gpus"])!=tuple(cell["gpus"])
                or (manifest_sha is not None and r.get("manifest_sha256")!=manifest_sha)
                or r["counter_period"] or (r["arrival_kind"]!=work.arrival)
                or r.get("warm_open_loop",False)!=cell.get("warm_open_loop",False)
                or (r["settings"]["algorithm"],r["settings"]["width"],
                    r["settings"]["verify_every"],r["settings"]["rounds"],
                    r["settings"]["fanout"])!=work.shape
                or (r["settings"].get("bon_fraction") or 0.)!=work.bon_share
                or abs(r["qps"]-work.qps)>1e-9):
            raise ValueError("A replay run violated its frozen workload or device assignment.")
        out[key]=r
    if len({r["trace_key"] for r in out.values()})>1:
        raise ValueError("Short replays were not offered the same exact requests.")
    return out


def seal(bundle,cell,stage,rows):
    work=validate(cell)
    seen=replay_records(rows,cell,stage["replay_keys"],stage.get("replay_manifest_sha256")) if stage else {}
    levels=cell.get("levels") or sorted(map(int,bundle["cost"]["models"]))
    if cell["proposed_level"] not in levels:
        raise ValueError("Frozen ablations must include the proposed policy.")
    # Freeze every reported prediction before any final serving response.
    # Other ablations have a zero-replay decision at the same training budget.
    decisions={}
    budgets=sorted({1,3,5}&set(range(1,cell["top_k"]+1))) if stage else [cell["top_k"]]
    for k in budgets:
        s=predict(bundle,cell,rows=list(seen.values()) if stage else None,k=k)
        decisions[str(k)]=s
    focus=decisions[str(cell["top_k"])]
    strict_cell=dict(cell,workload={**cell["workload"],"slo":"interactive","deadline":60})
    strict={str(k):predict(bundle,strict_cell,k=k) for k in budgets}
    strict_focus=strict[str(cell["top_k"])]
    primary=focus["methods"][str(cell["proposed_level"])]["choice"]
    staged=(focus["replayed_methods"].get(str(cell["proposed_level"]),{}).get("choice"))
    empirical=focus["baselines"]
    # All chosen policies must be observed. Additional oracle anchors are
    # chosen in the protocol, not from a final result.
    scope=order_of([
        *cell.get("oracle",[]),primary,staged,*[v.get("choice",v.get("key")) for v in empirical.values()],
        *(v["choice"] for v in focus["methods"].values()),
        *(d["baselines"]["B6_TriInferStyle"].get("choice") for d in decisions.values()),
        *(d["replayed_methods"].get(str(cell["proposed_level"]),{}).get("choice")
          for d in decisions.values()),
        *(v["choice"] for v in strict_focus["methods"].values()),
        *(v.get("choice",v.get("key")) for v in strict_focus["baselines"].values()),
    ])
    if not set(scope)<=set(focus["compatible"]):
        scope=[k for k in scope if k in focus["compatible"]]
    if len(scope)<2:
        raise ValueError("No meaningful matched comparison survived the structural screen.")
    native_starts={}
    for i,seed in enumerate(cell["seeds"]):
        keys=scope[i%len(scope):]+scope[:i%len(scope)]
        experiment=cell["name"]+"_r"+str(i+1)
        native_starts[experiment]=optimizer.deployment(
            focus,keys,manifest=cell["manifest"],port=cell["port"],arrival_seed=seed,
            warm=cell.get("warm",32),warm_manifest=cell.get("warm_manifest","cap_warm"),
            warm_open_loop=cell.get("warm_open_loop",False))
    return dict(schema=1,scope="BLIND_FINAL_PLACEMENT_RECEIPT",sealed_epoch=time(),
                cell=cell,native_starts=native_starts,decision_scope=scope,
                decisions=decisions,interactive_decisions=strict,
                replay=dict(requested=stage["replay_keys"] if stage else [],
                    received={k:dict(path=r["path"],sha256=r["sha256"],qualified=qualified(r))
                              for k,r in seen.items()}),
                primary_level=cell["proposed_level"],proposed_zero_replay=primary,
                proposed_with_replay=staged,workload=asdict(work))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("replay","seal"))
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--cell",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",type=Path)
    p.add_argument("--runs",type=Path,action="append",default=[])
    a=p.parse_args()
    bundle=json.loads(a.bundle.read_text())
    cell=json.loads(a.cell.read_text())
    ids=dict(bundle=optimizer.sha(a.bundle),cell=optimizer.sha(a.cell))
    if a.phase=="replay":
        data=replay(bundle,cell)
        data["input_sha256"]=ids
        optimizer.save(a.out/"replay_receipt.json",data)
        if data["suite"]:
            optimizer.save(a.out/"replay_suite.json",data["suite"]["cases"])
        print(json.dumps({"replay_trials":len(data["replay_keys"]),"status":data["replay_status"],
                          "tp":data["suite"]["tp_launcher"] if data["suite"] else None}))
    else:
        stage=json.loads(a.stage.read_text()) if a.stage else None
        if stage and stage["input_sha256"]!=ids:
            raise ValueError("The pre-replay model or cell contract changed.")
        rows=optimizer.read_training(a.runs,matched_short_replay=True) if a.runs else []
        data=seal(bundle,cell,stage,rows)
        data["input_sha256"]=dict(ids,stage=optimizer.sha(a.stage) if a.stage else None,
                                  replay={str(r):optimizer.sha(r) for r in a.runs})
        data["code_sha256"]={name:optimizer.sha(Path(__file__).with_name(name)) for name in (
            "protocol.py","optimizer.py","cost.py","capacity.py","baselines.py","demand.py","placement.py","online.py","suite.py","tp_suite.py",
            "launch_frozen.py")}
        optimizer.save(a.out/"frozen_receipt.json",data)
        for name,x in data["native_starts"].items():
            optimizer.save(a.out/(name+".json"),x["cases"])
        print(json.dumps({"heldout_trials":len(data["native_starts"]),"arms":len(data["decision_scope"]),
                          "proposed":data["proposed_zero_replay"],"with_replay":data["proposed_with_replay"]}))


if __name__=="__main__":
    main()
