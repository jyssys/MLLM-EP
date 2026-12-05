"""Generate the same bounded native tuning candidates for each feasible placement."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


PROFILES = {
    "reference": dict(gen_kv=12, v_kv=8, seqs=48, batch=4096),
    "higher_cap": dict(gen_kv=16, v_kv=8, seqs=64, batch=4096),
    "small_chunk": dict(gen_kv=12, v_kv=8, seqs=48, batch=2048),
}


def flags(**kw):
    return [piece for name,value in kw.items() for piece in ("--"+name.replace("_","-"),str(value))]


def cases(layouts, budget, qps):
    result=[]
    eligible={"pdv","pd","v","p","pv","d","dv"}
    for label,layout in layouts:
        roles=layout.split(",")
        if len(roles)!=budget or not set(roles)<=eligible:
            raise ValueError("Supply only placements with the declared GPU budget.")
        for name, values in PROFILES.items():
            w=flags(gen_kv=values["gen_kv"],v_kv=values["v_kv"],gen_seqs=values["seqs"],
                    v_seqs=48,gen_batch=values["batch"],v_batch=4096,v_context=4096)
            c=flags(algorithm="beam",width=4,fanout=2,rounds=8,verify_every=1,
                    step_tokens=512,max_tokens=1536,arrival_seed=906222,count=32,
                    warm=16,warm_wave=8,qps=qps,request_timeout=240)
            c+=["--semantic-steps","--warm-manifest","@runroot/workloads/math500_followup_held.json"]
            result.append(dict(name=label+"__"+name,layout=layout,worker=w,
                               arms=[dict(name="beam4_medium",manifest="math500_cal",args=c)]))
    return result


def select(rows, qps, deadline_s):
    grouped=defaultdict(list)
    for r in rows:
        if r["experiment"].startswith("tune_") and r["qps"]==qps:
            dp=next(x for x in r["deadlines"] if x["deadline_s"]==deadline_s)
            gp=dp["verified_completion_goodput"]
            ratio=dp["valid_verified"]/r["count"]
            d=r["native"].get("d", r["native"].get("agg", {}))
            grouped[r["model"],tuple(r["layout"])].append(dict(
                path=r["path"],name=r["case"].split("__")[-1],goodput=gp,
                p95_ms=r["final_ms"]["p95"],warm=r["warm"]["qualified"],
                preemptions=d.get("native_preemptions"),valid_fraction=ratio))
    summary=[]
    for (model,layout), arms in grouped.items():
        ready=[x for x in arms if x["warm"] and x["p95_ms"] is not None]
        elig=[x for x in ready if x["valid_fraction"]>=.9]
        rank=sorted(elig,key=lambda x:(-x["goodput"],x["p95_ms"],x["name"]))
        fallback=sorted(ready,key=lambda x:(-x["valid_fraction"],-x["goodput"],x["p95_ms"],x["name"]))
        summary.append(dict(model=model,layout=layout,eligible=rank,candidates=arms,
                            selected=(rank or fallback)[0]["name"] if ready else None,
                            selection_status=("ELIGIBLE_CALIBRATION" if rank else
                                              "FALLBACK_NO_ELIGIBLE_CALIBRATION" if fallback else
                                              "NO_WARM_EXECUTABLE_CONFIGURATION")))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--qps",type=float,required=True)
    p.add_argument("--layout",action="append",default=[],help="label=pdv,pdv")
    p.add_argument("--budget",type=int)
    p.add_argument("--runs",type=Path)
    p.add_argument("--deadline",type=int,choices=(30,60,120),default=60)
    a=p.parse_args()
    if a.runs:
        value=select(json.loads(a.runs.read_text())["runs"],a.qps,a.deadline)
    else:
        value=cases([x.split("=",1) for x in a.layout],a.budget,a.qps)
    with a.out.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
