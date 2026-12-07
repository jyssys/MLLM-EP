"""Judge sealed choices with matched Native long-load runs and both rate denominators."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.baselines import truth
from ..pdv_capacity_aware_placement.demand import from_run
from ..pdv_capacity_aware_placement.evaluate import (execution_ratio, interval, pct, problem_pairs,
                                                      quality_pairs)
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .trace_facts import DEADLINES


def metrics(row,w,reference):
    x=truth(row,w,reference["accuracy"])
    deadline=next(d for d in row["service_deadlines"] if d["deadline_s"]==w.deadline)
    common_span=row["sustained"]["observation_horizon_s"]+w.deadline
    on_time=deadline["verified_or_cot_complete"]
    return dict(x,key=row["case"],count=row["count"],verified=row["verified"],correct=row["correct"],
                on_time=on_time,goodput_registered=x["goodput"],goodput=on_time/common_span,
                common_observation_s=common_span,goodput_correct_registered=x["correct_goodput"],
                correct_goodput_common=round(deadline["correct_goodput"]*row["duration_s"])/common_span,
                verified_rate=row["verified"]/row["count"],final_p99_ms=row["final_ms"]["p99"],
                native_queues=row["sustained"]["interior_windows"],
                drained_s=row["sustained"]["drain_s"],warm=row["warm"],
                paired_quality=quality_pairs(problem_pairs(row,reference)),
                measured_work_ratio=execution_ratio(row,reference),duration_s=row["duration_s"],
                work_per_offered=row["per_offered_work"],layout=row["layout"],
                gpu_seconds_per_answer=row["gpu_seconds_per_complete"],source=row["path"],sha256=row["sha256"])


def best_of(rows,condition="eligible",metric="goodput"):
    possible=[r for r in rows.values() if r[condition] and r[metric]>0]
    return min(possible,key=lambda r:(-r[metric],r["p95_ms"] if r["p95_ms"] is not None else 1e12,r["key"]),
               default=None)


def adjudicate(choices,truth, *, metric, quality="eligible"):
    best=best_of(truth,quality,metric)
    output={}
    for name,k in choices.items():
        m=truth.get(k)
        verdict=m is not None and m[quality] and m[metric]>0
        unsampled=k is not None and m is None
        if not best or unsampled:
            regret=None
        else:
            regret=(best[metric]-m[metric])/best[metric] if verdict else 1.
        output[name]=dict(key=k,observed=not unsampled,eligible=verdict,
                          regret=regret,missed=bool(best and not verdict and not unsampled),
                          false_feasible=bool(m and not verdict),p95_ms=m["p95_ms"] if m else None,
                          goodput=m[metric] if m else 0.,
                          relative_p95_to_best=(m["p95_ms"]/best["p95_ms"]
                              if verdict and best and m["p95_ms"] is not None and best["p95_ms"] else None))
    return dict(restricted_best=best["key"] if best else None,methods=output)


def bind(row,receipt,lock):
    a=receipt["command"]
    p=row["settings"]
    if (a["split"] not in ("final","confirm") or row["pair"]!=a["pair"] or
            row["gpus"]!=a["gpus"] or row["seed"]!=a["seed"] or row["count"]!=a["count"] or
            row["case"] not in a["layout"] or row["manifest_sha256"]!=receipt["source_sha256"] or
            row["qps"]!=a["qps"] or row["arrival_kind"]!=a["arrival"] or
            row["measurement_epoch"]<receipt["epoch"] or row["measurement_epoch"]<lock["epoch"] or
            p["algorithm"]!=a["search"] or p["width"]!=a["width"] or p["verify_every"]!=a["interval"] or
            (p.get("bon_fraction") or 0)!=a["bon_fraction"]):
        raise ValueError(f"Final trace is outside its pre-measurement lock: {row['path']}.")


def case(experiment,rows,lock):
    c=lock["cases"][experiment]
    registration=Path(c["registration"])
    if sha(registration)!=c["registration_sha256"]:
        raise ValueError("Registration receipt changed.")
    reg=json.loads(registration.read_text())
    for row in rows:
        bind(row,reg,lock)
    if len({r["trace_key"] for r in rows})!=1:
        raise ValueError("Held-out layouts did not run the same arrival and question trace.")
    w=from_run(rows[0],reg["command"]["deadline"])
    arms={r["case"]:r for r in rows}
    if len(arms)!=len(rows):
        raise ValueError("One physical layout per independent server-suite cell.")
    ref=arms.get(c["quality_reference"])
    metrics_by={k:metrics(r,w,ref) for k,r in arms.items()} if ref else {}
    modes={}
    for condition in ("eligible","sustained_eligible"):
        for metric in ("goodput","goodput_registered"):
            modes[f"{condition}_{metric}"]=adjudicate(c["choices"],metrics_by,metric=metric,quality=condition)
    missing=sorted(set(reg["command"]["layout"])-arms.keys())
    return dict(experiment=experiment,family=c["family"],deadline=w.deadline,choices=c["choices"],
                profiling=c.get("profile_charges",{}),gpus=rows[0]["gpus"],pair=rows[0]["pair"],
                dataset=rows[0]["dataset"],qps=rows[0]["qps"],count=rows[0]["count"],
                algorithm=reg["command"]["search"],width=reg["command"]["width"],
                interval=reg["command"]["interval"],bon_fraction=reg["command"]["bon_fraction"],
                split=reg["command"]["split"],arrivals=rows[0]["arrival_kind"],
                trace_key=rows[0]["trace_key"],missing_layouts=missing,
                results=modes,metrics=metrics_by)


def aggregate(cells, key):
    by=defaultdict(list)
    for c in cells:
        for method,r in c["results"][key]["methods"].items():
            by[method].append(r)
    out={}
    for m,rows in by.items():
        rr=[r["regret"] for r in rows if r["regret"] is not None]
        out[m]=dict(n=len(rows),regret_n=len(rr),median=pct(rr,.5),p90=pct(rr,.9),p95=pct(rr,.95),
                    worst=max(rr,default=None),missed=sum(r["missed"] for r in rows),
                    false_feasible=sum(r["false_feasible"] for r in rows),
                    unobserved=sum(not r["observed"] for r in rows))
    return out


def repeated_quality(groups, lock, cells):
    families=defaultdict(lambda: defaultdict(list))
    for c in cells:
        e=c["experiment"]
        x=lock["cases"][e]
        rows={r["case"]:r for r in groups[e]}
        base=rows.get(x["quality_reference"])
        if not base:
            continue
        for method,name in c["choices"].items():
            if name in rows:
                families[c["family"]][method].append(problem_pairs(rows[name],base))
    return {family:{method:dict(starts=len(samples),**pool_problem_delta(samples))
                    for method,samples in methods.items()} for family,methods in families.items()}


def selected_quality(groups,cells):
    candidates=("pred_D4","profile_phase","profile_queue","profile_burst","profile_joint_scout",
                "profile_incumbent_generic","profile_incumbent_phase")
    controls=("B1_FixedHybrid","profile_tri","profile_emp","profile_halving","profile_generic",
              "profile_queue","profile_long","profile_incumbent_generic")
    data=defaultdict(lambda:defaultdict(list))
    for c in cells:
        arms={r["case"]:r for r in groups[c["experiment"]]}
        selections=c["choices"]
        for x in candidates:
            for y in controls:
                if x==y or selections.get(x) not in arms or selections.get(y) not in arms:
                    continue
                data[c["family"]][f"{x} vs {y}"].append(problem_pairs(arms[selections[x]],arms[selections[y]]))
    return {family:{comparison:dict(starts=len(samples),**pool_problem_delta(samples))
                    for comparison,samples in pairs.items()} for family,pairs in data.items()}


def pool_problem_delta(samples):
    problems=defaultdict(list)
    for sample in samples:
        for problem,delta in sample.items():
            problems[problem].append(delta)
    return quality_pairs({k:mean(v) for k,v in problems.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("locked","runs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    lock=json.loads(a.locked.read_text())
    groups=defaultdict(list)
    for r in json.loads(a.runs.read_text())["runs"]:
        if r["experiment"] in lock["cases"]:
            groups[r["experiment"]].append(r)
    rows=[case(e,sorted(v,key=lambda r:r["case"]),lock) for e,v in groups.items()]
    out=dict(scope="MEASURED_NATIVE_HELD_OUT",sealed_sha256=sha(a.locked),runs_sha256=sha(a.runs),
        cells=rows,missing_starts=sorted(lock["cases"].keys()-groups.keys()),
        summaries={k:aggregate(rows,k) for k in rows[0]["results"]} if rows else {},
        repeated_quality=repeated_quality(groups,lock,rows),paired_selected_quality=selected_quality(groups,rows),
        caveat="Restricted measured layouts only. Treat correlated starts and small tail samples with caution. "
               "Eligible uses registered raw quality floor; formal -3pp non-inferiority is separate. "
               "Common observation includes the submission span and deadline; registered throughput includes drain.")
    save(a.out,out)
    print(len(rows),out["missing_starts"])


if __name__=="__main__":
    main()
