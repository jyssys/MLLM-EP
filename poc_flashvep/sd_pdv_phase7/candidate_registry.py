"""Enumerate legal physical topologies and attach exactness receipts."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import re

from .common import digest, read, write


METHODS = {"ar": (0,), "eagle3": (3, 5, 7), "dflash": (7, 15)}
BUDGETS = (2, 3, 4, 5, 6, 8)
STAGE_TP = {"pd_p_tp2": (2,1), "pd_dv_tp2": (1,2), "pd_tp2": (2,2)}


@dataclass(frozen=True)
class Layout:
    name: str
    budget: int
    family: str
    agg: int = 0
    p: int = 0
    dv: int = 0
    agg_tp: int = 1
    p_tp: int = 1
    dv_tp: int = 1

    @property
    def target_tp(self):
        return self.agg_tp if self.agg else self.dv_tp

    @property
    def generation_workers(self):
        return self.agg or self.dv

    @property
    def compute_gpus(self):
        return self.agg*self.agg_tp + self.p*self.p_tp + self.dv*self.dv_tp


def native_layout(name, budget):
    if budget not in BUDGETS:
        raise ValueError("Invalid physical budget.")
    if name == "agg":
        layout = Layout(name,budget,"Agg",agg=budget)
    elif m := re.fullmatch(r"agg_tp([248])", name):
        tp=int(m[1])
        if budget%tp:
            raise ValueError("Tensor groups must divide the budget.")
        layout=Layout(name,budget,"Agg",agg=budget//tp,agg_tp=tp)
    elif name == "pd":
        layout=Layout(name,budget,"P/DV",p=1,dv=1)
    elif name in STAGE_TP:
        p_tp,dv_tp=STAGE_TP[name]
        layout=Layout(name,budget,"P/DV",p=1,dv=1,p_tp=p_tp,dv_tp=dv_tp)
    elif m := re.fullmatch(r"(\d+)p_(\d+)dv", name):
        layout=Layout(name,budget,"P/DV",p=int(m[1]),dv=int(m[2]))
        if min(layout.p,layout.dv)<1:
            raise ValueError("Every stage needs an independent worker.")
    else:
        raise ValueError(f"Not a registered native layout: {name}")
    if layout.compute_gpus!=budget:
        raise ValueError("Count TP ranks as physical devices.")
    return layout


def legal(budget):
    names = ["agg"]+[f"agg_tp{tp}" for tp in (2,4,8) if budget%tp==0]
    names += ["pd"] if budget==2 else [f"{p}p_{budget-p}dv" for p in range(1,budget)]
    names += [name for name,tps in STAGE_TP.items() if sum(tps)==budget]
    return [native_layout(name,budget) for name in names]


def physical_plan(path):
    p=read(path)
    workers={}
    for w in p["servers"]:
        g=set(map(int,w.get("target_physical_gpus",[w["gpu"]])))
        if any(g & other for _,other in workers.values()):
            raise ValueError("Two native workers share physical GPUs.")
        workers[str(w["gpu"])]=w["role"],g
    return len(set().union(*(g for _,g in workers.values()))),p


def context_feasible(candidate, context, kv_gib=24, max_context=18432):
    # Qwen3-8B: 36 layers, 8 KV heads, dimension 128, BF16 K and V.
    # This only checks one maximum sequence. Runtime admissions determine
    # sustainable batch capacity. It does not count alternative replicas as KV.
    if not 0<context<=max_context:
        return False
    kv_bytes=2*36*8*128*2*(16*((context+15)//16))
    stage_tp=min(candidate.p_tp,candidate.dv_tp) if candidate.p else candidate.agg_tp
    return kv_bytes <= kv_gib*(1<<30)*stage_tp


def observed_gates(paths):
    gates={}
    for path in paths:
        for r in read(path):
            f=r.get("candidate")
            if not f or r.get("status")!="GREEDY_FULL_OUTPUT" or not r.get("offered"):
                continue
            plan=Path(f).parent/"plan.json"
            if not plan.is_file():
                continue
            try:
                budget,p=physical_plan(plan)
                layout=native_layout(p["layout"],budget)
            except ValueError:
                continue
            if r.get("reference"):
                refplan=Path(r["reference"]).parent/"plan.json"
                if not refplan.exists():
                    continue
                rb,rp=physical_plan(refplan)
                target=next((w for w in rp["servers"] if w["role"] in ("agg","d")),None)
                if rp["method"]!="ar" or not target or target.get("target_tp",1)!=layout.target_tp:
                    continue
            else:
                continue
            key=(p["method"],p["k"],budget,p["layout"])
            gates.setdefault(key,[]).append(dict(
                source=str(path),sha256=digest(path),path=f,reference=r["reference"],
                passed=bool(r["passed"]),n=r["offered"],workload=r.get("workload")))
    return gates


def registry(paths):
    gates=observed_gates(paths)
    rows=[]
    for method,ks in METHODS.items():
        for k in ks:
            for budget in BUDGETS:
                for candidate in legal(budget):
                    key=(method,k,budget,candidate.name)
                    matched=gates.get(key,[])
                    if any(not g["passed"] for g in matched):
                        scope="HOLD_RUNTIME_CORRECTNESS"
                    elif matched:
                        scope="QUALIFIED_SAME_TP_GREEDY"
                    elif method=="ar" and max(candidate.agg_tp,candidate.p_tp,candidate.dv_tp)<=2:
                        scope="NATIVE_AR_CONTROL"
                    else:
                        scope="NOT_QUALIFIED"
                    rows.append(asdict(candidate)|dict(method=method,k=k,scope=scope,gates=matched))
    return rows


def job_key(method,k,budget,layout):
    return method,int(k),int(budget),layout


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=registry(a.gate)
    write(a.out, rows)
    print("Native candidates:",len(rows),"SD qualified:",
          sum(r["scope"]=="QUALIFIED_SAME_TP_GREEDY" for r in rows))


if __name__=="__main__":
    main()
