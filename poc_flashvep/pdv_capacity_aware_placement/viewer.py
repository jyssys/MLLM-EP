"""Render a self-contained viewer of frozen decisions and measured native outcomes."""

import argparse
import json
from pathlib import Path

from .optimizer import sha


def predicted(plan,receipt,name,k,level):
    w=plan["workload"]
    selected=plan["methods"][str(level)]
    replay=plan.get("replayed_methods",{}).get(str(level),{})
    by_key={}
    for r in selected["predictions"]:
        key=r.get("key",r.get("placement_key"))
        if key is None:
            continue
        by_key[key]={k:r[k] for k in ("estimate_available","p95_ms","goodput","pass_rate","feasible",
                     "guarded_capacity_warning","model_pruned","unknown_capacity_roles","predicted_bottleneck",
                     "structural_capacity_req_s","effective_capacity_req_s","capacity_floor",
                     "stage_pressure","queue","evidence","reason","saturated_proxy","calibration_bracket") if k in r}
        if r.get("demand"):
            by_key[key]["demand"]=r["demand"]["work"]
        if r.get("rates"):
            by_key[key]["rates"]={q:dict(rate=x["rate"],source=x["source"]) for q,x in r["rates"].items()}
    by_key.update({key:dict(estimate_available=False,reason=m["status"],memory=m["devices"])
                   for key,m in plan["structurally_pruned"].items()})
    for key,m in plan["compatible"].items():
        by_key[key].update(workers=m["assignment"]["workers"],slot_roles=m["assignment"]["slot_roles"],
                           assignment=m["assignment"]["native_worker_groups"],config=m["configuration_profile"],
                           memory=m["memory"]["devices"])
    return dict(name=name,k=k,level=level,work=w,primary=selected["choice"],replayed=replay.get("choice"),
                replay_kind=replay.get("replay_kind"),replay_used=replay.get("replay_used"),
                model_rank=selected["ranking"],shortlist=selected["shortlist"],counts=plan["counts"],
                model_sha=receipt["input_sha256"]["bundle"],baseline=plan["baselines"]["B6_TriInferStyle"],
                empirical=plan["baselines"].get("B7_Empirical",{}).get("key"),
                empirical_guard=plan["baselines"].get("P_EmpiricalCapacityGuard"),
                warm_open_loop=receipt.get("cell",{}).get("warm_open_loop"),
                candidates=by_key,reports=[])


def build(seals,evaluations,direct,level):
    groups={}
    logical={}
    for path in seals:
        rec=json.loads(path.read_text())
        name=rec["cell"]["name"]
        primary=rec["primary_level"] if level is None else level
        for kind in ("decisions","interactive_decisions"):
            for k,plan in rec.get(kind,{}).items():
                group=predicted(plan,rec,name,int(k),primary)
                group["decision_receipt"]=str(path)
                # A timing-only replacement has the same decision and no first
                # Native output. Keep both possible start IDs attached to it.
                canonical=(name,int(k),plan["workload"]["slo"],group["model_sha"])
                if canonical in logical:
                    first=logical[canonical]
                    if any(first[key]!=group[key] for key in ("work","primary","replayed","shortlist","candidates")):
                        raise ValueError("Two receipts disagree on one frozen decision.")
                    first["related_receipts"].append(str(path))
                    group=first
                else:
                    group["related_receipts"]=[str(path)]
                    logical[canonical]=group
                for start in rec["native_starts"]:
                    groups[start,int(k),plan["workload"]["slo"]]=group
    for path in direct:
        plan=json.loads(path.read_text())
        a=int(next(iter(plan["methods"]))) if level is None else level
        group=predicted(plan,{"input_sha256":{"bundle":None}},path.stem,3,a)
        group["decision_receipt"]=str(path)
        groups[path.stem,3,plan["workload"]["slo"]]=group
    for path in evaluations:
        k,data=path
        evaluation=json.loads(data.read_text())
        for c in evaluation["cells"]:
            g=groups.get((c["experiment"],k,c["slo"]))
            if g:
                name="A"+str(g["level"])
                r=c["methods"].get(name,{})
                rr=c["methods"].get(name+"_R"+str(k),{})
                guard=c["methods"].get("P_EmpiricalCapacityGuard",{})
                g["reports"].append(dict(
                    name=c["experiment"],seed=c["seed"],truth=c["layout_truth"],best=c["oracle"],
                    regret=r.get("regret"),replay_regret=rr.get("regret"),scope=c["scope"],
                    empirical_guard_regret=guard.get("regret"),
                    missing=c["missing_arms"],trace=c["trace_key"],arms=c["arms"],source=str(data)))
    external=[]
    seen=set()
    for y in groups.values():
        pair=y["name"],y["k"],y["work"]["slo"],y["model_sha"]
        if pair not in seen:
            seen.add(pair)
            y["reports"].sort(key=lambda r:r["name"])
            external.append(y)
    return dict(schema=1,cases=external,source_sha256={str(p):sha(p) for p in
                [*seals,*direct,*(v for _,v in evaluations)]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal",type=Path,action="append",default=[])
    p.add_argument("--decision",type=Path,action="append",default=[])
    p.add_argument("--evaluation",action="append",default=[],metavar="TOPK:PATH")
    p.add_argument("--level",type=int)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    supplied=[(int(s.split(":",1)[0]),Path(s.split(":",1)[1])) for s in a.evaluation]
    data=build(a.seal,supplied,a.decision,a.level)
    if not data["cases"]:
        p.error("Supply a frozen decision or a labeled prediction.")
    template=Path(__file__).with_name("viewer_template.html").read_text()
    serialized=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        f.write(template.replace("/*__PDV_DATA__*/",serialized))
    print(f"{len(data['cases'])} decision views saved.")


if __name__=="__main__":
    main()
