"""Choose from development data and seal fixed deployments before serving."""

import argparse
from collections import defaultdict
import json
from math import log
from pathlib import Path
from random import Random
from statistics import median
from time import time

from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from .evaluation import primary, scores
from .serve import sources


def points_at(q,seed,seconds):
    rng=Random(seed)
    n=1
    t=0.
    while t<seconds:
        next_gap=rng.expovariate(q)
        if t+next_gap>seconds:
            break
        t+=next_gap
        n+=1
    return n,t


def qualified(registry, spec, selection):
    needed=(spec["method"],spec["workload"],selection["layout"],
            selection["producer_k"],sorted(spec["gpus"]),selection["ks"])
    return [x for x in registry if x["status"]=="QUALIFIED_GREEDY" and
            (x["method"],x["workload"],x["layout"],x["producer_k"],
             x["physical_gpus"],x["worker_ks"])==needed and
            (not spec.get("require_cancellation") or len(set(selection["ks"]))<2
             or x.get("cancellation_qualified"))]


def trace_cell(row):
    return tuple(row.get(k) for k in ("qps","offered","prompt_order_sha256","arrival","arrival_seed"))


def safeguards(row, baseline):
    if baseline is None:
        return None
    necessary=("ttft_ms_p95","e2e_ms_p95","throughput_tok_s")
    if any(row.get(k) is None or not baseline.get(k) for k in necessary):
        return None
    return all(row[k]<=1.05*baseline[k] for k in necessary[:2]) and (
               row["throughput_tok_s"]>=.95*baseline["throughput_tok_s"])


def choose(development, spec, system, policies, registry):
    m=spec["method"]
    workload=spec["workload"]
    gpus=sorted(spec["gpus"])
    using=[r for r in development if r["method"]==m and r["workload"]==workload
           and r["gpus"]==gpus and r["evidence"]=="DEVELOPMENT_SCREEN"]
    references={}
    for r in using:
        if (r["heterogeneous"] or r["layout"].startswith(("agg","pv_"))
                or r.get("tpot_ms_p95") is None):
            continue
        baseline=dict(ks=r["workers_k"],producer_k=r["producer_k"],layout=r["layout"])
        if not qualified(registry,spec,baseline):
            continue
        key=trace_cell(r)
        rank=(r["primary_feasible"],r["goodput"],-r["tpot_ms_p95"])
        if key not in references or rank>references[key][0]:
            references[key]=(rank,r)
    grouped=defaultdict(list)
    for r in using:
        if system in {"HOM","HOM_LAYOUT"}:
            if r["heterogeneous"] or r["layout"].startswith(("agg","pv_")):
                continue
        elif system.startswith("TP"):
            if r["layout"]!=policies[system]["layout"]:
                continue
        elif not r["heterogeneous"] or r["policy"]!=policies[system]["policy"]:
            continue
        if not r.get("tpot_ms_p95"):
            continue
        grouped[r["layout"],tuple(r["workers_k"]),r["producer_k"]].append(r)
    options=[]
    for (name,ks,p_k), arms in sorted(grouped.items()):
        candidate=dict(layout=name,ks=list(ks),producer_k=p_k)
        if not qualified(registry,spec,candidate):
            continue
        target=spec.get("target_qps")
        if target:
            # Match relative load using the historical calibration grid.
            # When distances tie, favor the higher registered load.
            close=min({r["qps"] for r in arms},key=lambda q:(abs(log(q/target)),-q))
            arms=[r for r in arms if r["qps"]==close]
        passing=[r for r in arms if r["primary_feasible"]]
        guarded=[r for r in passing if safeguards(r,references.get(trace_cell(r),(None,None))[1])]
        adaptive=system not in {"HOM","HOM_LAYOUT","TP_AGG2","TP_AGG4","TP_PVD2","TP_PVD4"}
        if passing:
            cand=max(guarded if adaptive and guarded else passing,
                     key=lambda r:(r["goodput"],-r["tpot_ms_p95"],
                     -r["e2e_ms_p95"],-r["ttft_ms_p95"]))
        else:
            cand=max(arms,key=lambda r:(r["attainment"],r["goodput"],-r["tpot_ms_p95"]))
        comparator=references.get(trace_cell(cand),(None,None))[1]
        options.append(dict(**candidate,
             feasible_screen=bool(passing),best_selection_run=cand["run"],qps=cand["qps"],
             development_safeguard_met=safeguards(cand,comparator),
             development_safeguard_reference=comparator["run"] if comparator else None,
             target_qps=target,
             ranks=[bool(passing),not adaptive or bool(guarded),
                    cand["goodput"] if passing else cand["attainment"],
                    -cand["tpot_ms_p95"],-cand["e2e_ms_p95"],-cand["ttft_ms_p95"]],
             screened_points=len(arms),median_screening_attainment=median(r["attainment"] for r in arms)))
    ranked=sorted(options,key=lambda r:r["ranks"],reverse=True)
    return ranked[0] if ranked else None,ranked


def development_rows(raw, banks):
    """Only use archived completed cohorts from the registered development bank."""
    for path in sorted((raw/"runs").glob("dev_*/*/0*_0.json")):
        try:
            r=scores(path)[0]
        except json.JSONDecodeError:
            # Another GPU group can still be writing its development receipt.
            continue
        if (r["bank_split"]!="screen" or
                banks["banks"]["screen:"+r["workload"]]["sha256"]!=r["bank_sha256"]):
            raise ValueError(f"Development cannot use another prompt bank: {path}")
        yield r


POLICIES={"HOM":{"policy":"rr"},"HOM_LAYOUT":{"policy":"rr"},
          "H6":{"policy":"rr"},"H7":{"policy":"queue"},
          "H8":{"policy":"aggregate"},"H9":{"policy":"hswa"},"FEEDBACK":{"policy":"feedback"},
          "TP_AGG2":{"layout":"agg_tp2"},"TP_AGG4":{"layout":"agg_tp4"},
          "TP_PVD2":{"layout":"pv_tp2_d"},"TP_PVD4":{"layout":"pv_tp4_d"}}


def build_arm(raw,series,system,config,manifest,i,override=None):
    w=series["workload"]
    m=series["method"]
    gpus=series["gpus"]
    base=f"test_{series['id']}_{system.lower()}_r{series.get('repeat',1)}"
    out=raw/"runs"/base
    bank=manifest["banks"]["confirm:"+w]
    path=Path(bank["bank"])
    if digest(path)!=bank["sha256"]:
        raise ValueError("The registered input-only test bank changed.")
    warm=bank["warm"]
    available=read(path)["rows"][warm:]
    rate_counts=[]
    targets=[]
    arrival_budget_s=0.
    for offered in series["qps"]:
        sustained=offered in series["sustained"]
        n,elapsed=points_at(offered,series["seed"],series.get("seconds",198.)) if sustained else (96,96/offered)
        arrival_budget_s+=elapsed
        if n>len(available):
            raise ValueError("The requested trace is longer than the frozen test bank.")
        rate_counts.append([w,float(offered),n])
        targets.append(dict(workload=w,qps=float(offered),n=n,arrival="poisson",seed=series["seed"],
            intended_sustained=sustained,
            prompt_order_sha256=fingerprint([r["prompt_sha256"] for r in available[:n]])))
    pol = POLICIES[system]["policy"] if "policy" in POLICIES[system] else "rr"
    if override:
        pol=override
    fit=series.get("fit")
    ks=config["ks"] if (system not in {"TP_AGG2","TP_AGG4","TP_PVD2","TP_PVD4"}
                         and len(gpus)>=3) else []
    if system in {"HOM","HOM_LAYOUT"} and pol=="rr" and ks and set(ks)=={config["producer_k"]}:
        # The unchanged Native round robin already selects these same workers.
        # Do not burden the uniform-K baseline with an unused policy wrapper.
        ks=[]
    threshold=primary(w)
    cfg=dict(ks=ks,policy=pol,fit=fit,fit_sha256=digest(Path(fit)) if fit else None,
             cancel=False,cancel_fresh_http=False,tpot=threshold.tpot_ms,
             burst=threshold.burst_ms,counts=rate_counts)
    args=["--gpus",",".join(map(str,gpus)),"--out",str(out),"--method",m,
        "--k",str(config["producer_k"]),"--layouts",config["layout"],"--port",str(27200+40*(i%85)),
        "--workloads",",".join(f"{a}:{b}" for a,b,_ in rate_counts),
        "--n",str(max(x[2] for x in rate_counts)),"--warm",str(warm),"--pools",str(path.parent),
        "--split","confirm","--seed",str(series["seed"]),"--arrival","poisson",
        "--context","18432","--batch","8192","--timeout","145","--monitor-memory",
        "--cache",str(raw/f"cache_{m}")]
    if system.startswith("TP_PVD"):
        args.extend(["--shared-policy","bounded","--shared-merge-us","250",
                     "--shared-transport","mapped_host","--shared-control","packed",
                     "--shared-single-view","--shared-draft-graph","FULL_DECODE_ONLY","--shared-telemetry"])
    extras=["--h-policy",pol,"--h-tpot",str(cfg["tpot"]),"--h-burst",str(cfg["burst"]),
            "--h-counts",",".join(f"{a}:{b}:{n}" for a,b,n in rate_counts)]
    if ks:
        extras+=["--h-dv-ks",",".join(map(str,ks))]
    if fit:
        extras+=["--h-fit",str(fit)]
    if series.get("extra_native"):
        args+=series["extra_native"]
    return base,dict(name=base,system=system,protocol=series.get("protocol","A"),method=m,
        case_id=series["id"],layout=config["layout"],gpus=gpus,repeat=series.get("repeat",1),
        args=args,h_flags=extras,
        routing=cfg,banks={w:bank["sha256"]},points=targets,configuration=config,
        correctness_receipt=series.get("correctness"),
        minimum_lease_time_s=int(420+arrival_budget_s+30*len(targets)))


def freeze(raw, spec_path, inputs, out):
    cases=read(spec_path)
    banks=read(inputs/"manifest.json")
    leakage=read(inputs/"leakage_receipt.json")
    if (not leakage or not all(v==0 for k,v in leakage.items() if k.endswith("_overlap"))
            or not {"dev_test_source_overlap","dev_test_prompt_overlap",
                    "history_test_source_overlap","history_test_prompt_overlap"} <= leakage.keys()):
        raise ValueError("The input leakage check did not pass.")
    dev=list(development_rows(raw,banks))
    arms, decisions={},[]
    out.mkdir()
    for series in cases:
        reproducibility=series.get("correctness")
        if not reproducibility or not Path(reproducibility).is_file():
            raise ValueError("Seal only configurations with a recorded correctness gate.")
        registry=read(Path(reproducibility))
        for system in series["systems"]:
            explicit=series.get("fixed",{}).get(system)
            selection,ranked=(explicit,[explicit]) if explicit else choose(dev,series,system,POLICIES,registry)
            if selection and not qualified(registry,series,selection):
                raise ValueError("The exact frozen worker vector is not correctness-qualified.")
            decisions.append(dict(case=series["id"],system=system,selection=selection,candidates=ranked))
            if not selection:
                continue
            execution=series|series.get("system_grids",{}).get(system,{})
            name,arm=build_arm(raw,execution,system,selection,banks,len(arms),
                               series.get("overrides",{}).get(system))
            if name in arms:
                raise ValueError("The input series registers a duplicate held-out run.")
            arms[name]=arm
    write(out/"deployment_choices.json",decisions)
    lock=out/"selection_lock.json"
    write(lock,dict(sealed_epoch=time(),source_sha256=sources(),arms=arms,
        inputs_sha256=digest(inputs/"manifest.json"),study_sha256=digest(spec_path),
        choices_sha256=digest(out/"deployment_choices.json"),
        calibration_source_sha256={r["path"]:r["source_sha256"] for r in dev},
        correctness_sha256={s["correctness"]:digest(Path(s["correctness"])) for s in cases},
        leakage_receipt_sha256=digest(inputs/"leakage_receipt.json"),
        scope="Fixed deployment across QPS, independent starts and fixed pre-deployment routing fits."))
    commands=[]
    for arm in arms.values():
        commands.append(dict(name=arm["name"],module=__package__+".serve",gpus=arm["gpus"],
            args=arm["args"][4:]+arm["h_flags"]+
                 ["--h-lock",str(lock),"--h-digest",digest(lock)],
            min_remaining_s=arm["minimum_lease_time_s"],env={"SD6_DMA_MARKS":"0"}))
    write(out/"heldout_commands.json",commands)
    print("Sealed",len(arms),"deployments",digest(lock),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","study","inputs","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    freeze(a.raw,a.study,a.inputs,a.out)


if __name__=="__main__":
    main()
