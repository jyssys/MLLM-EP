"""Freeze serving commands and score only the executed, locked candidates."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import time

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.test_contracts import scheduled
from ..sd_pdv_phase8.serving import summarize as serving_metrics
from .policy import Config


FILES = ("policy.py","scheduler.py","serve.py","telemetry.py","device_events.py")
CONTRACT_KEYS = ("gpus","method","k","layouts","workloads","seed","arrival","n","warm","split")


def seal(raw, agenda, selection):
    sources = {k:sha256((Path(__file__).parent/k).read_bytes()).hexdigest() for k in FILES}
    arms={}
    bank_contracts={}
    for sketch in agenda:
        if not sketch["name"].startswith("test_") or sketch["name"] in arms:
            raise ValueError("Held-out arm names must be unique and use the test_ prefix.")
        if (raw/"runs"/sketch["name"]).exists():
            raise ValueError("A held-out run already exists. Do not re-seal it.")
        config = Config(**sketch["policy_config"])
        require = dict(zip(CONTRACT_KEYS,(str(sketch[k]) for k in CONTRACT_KEYS),strict=True))
        bank = Path(sketch["bank"])
        if bank not in bank_contracts:
            bank_contracts[bank]=digest(bank),len(read(bank)["rows"])
        bank_sha,size = bank_contracts[bank]
        if bank_sha!=sketch["bank_sha256"]:
            raise ValueError("A test bank differs from its input seal.")
        work = require["workloads"].split(":")
        if (len(work)!=2 or "," in require["workloads"] or
                bank.name!=f"{work[0]}.{require['split']}.json"):
            raise ValueError("Register a single workload and its exact test bank.")
        if size < int(require["n"])+int(require["warm"]):
            raise ValueError("The frozen bank does not cover its warm and measured request counts.")
        arr = scheduled(int(require["n"]),float(require["workloads"].split(":")[1]),
                        require["arrival"],int(require["seed"]))
        parts = [str(v) for v in sketch["native_options"]]
        args = ["--gpus",require["gpus"],"--out",str(raw/"runs"/sketch["name"])]
        for k in CONTRACT_KEYS[1:]:
            args.extend(("--"+k,require[k]))
        args.extend(("--pools",str(bank.parent),"--batch",str(sketch["static_global"]),*parts))
        arms[sketch["name"]]=dict(sketch, argv_contract=require, native_arguments=args,
                  policy_config=asdict(config), arrivals_s=arr, sample_every=sketch.get("sample_every",0),
                  cuda_sample=sketch.get("cuda_sample",0), verify_cap=sketch.get("verify_cap",0),
                  policy_on_producer=sketch.get("policy_on_producer",False))
    return dict(epoch=time(),arms=arms,scheduler_source_sha256=sources,
                deployment_selection_sha256=digest(selection) if selection else None,
                scope="Freeze before launching the first listed held-out server.")


def arm_command(lock_path, arm):
    cfg=arm["policy_config"]
    options=["--p9-policy",cfg["mode"],"--p9-prefill-cap",str(cfg["prefill"]),
       "--p9-tpot",str(cfg["tpot"]),"--p9-burst",str(cfg["gap"]),"--p9-aging",str(cfg["aging"]),
       "--p9-floor",str(cfg["floor"]),"--p9-prior",str(cfg["prior"]),
       "--p9-verify-cap",str(arm["verify_cap"]),"--p9-sample",str(arm["sample_every"]),
       "--p9-cuda-sample",str(arm["cuda_sample"]),"--p9-lock",str(lock_path),
       "--p9-lock-digest",digest(lock_path),"--p9-decision-tag",arm["tag"]]
    if arm["policy_on_producer"]:
        options.append("--p9-producer")
    return dict(name=arm["name"],module="poc_flashvep.sd_pdv_phase9.serve",
                args=[*arm["native_arguments"][4:],*options],
                min_remaining_s=780 if int(arm["n"])>=1000 else 540)


def verify_execution(raw, lock_path, lock, arm):
    folder=raw/"runs"/arm["name"]
    workload=arm["workloads"].split(":")[0]
    candidates=list((folder/arm["layouts"]).glob(f"0*_{workload}_0.json"))
    receipt=folder/"phase9_policy.json"
    if len(candidates)!=1 or not receipt.exists():
        return dict(arm=arm["name"],scenario=arm["scenario"],evidence="UNMEASURED")
    path=candidates[0]
    data=read(path)
    original=read(arm["bank"])
    permission=read(receipt)
    reference=original["rows"][int(arm["warm"]):int(arm["warm"])+int(arm["n"])]
    rows = data["rows"]
    target=arm["arrivals_s"]
    if (digest(arm["bank"])!=arm["bank_sha256"]
            or permission["selection_lock_sha256"]!=digest(lock_path)
            or permission["source_sha256"]!=lock["scheduler_source_sha256"]
            or permission["decision_tag"]!=arm["tag"]
            or len(reference)!=len(rows) or len(rows)!=len(target)):
        raise ValueError(f"Contract violation in {arm['name']}.")
    actual=[r["scheduled"]-rows[0]["scheduled"] for r in rows]
    drift=max(abs(a-b) for a,b in zip(actual,target,strict=True))
    if drift>2e-6 or any(r["prompt_sha256"]!=f["prompt_sha256"] for r,f in zip(rows,reference,strict=True)):
        raise ValueError(f"Unmatched arrivals or prompts in {arm['name']}.")
    scored=serving_metrics(path,raw)
    return scored | dict(arm=arm["name"],scenario=arm["scenario"],tag=arm["tag"],
                        policy=arm["policy_config"]["mode"],global_tokens=arm["static_global"],
                        prefill_limit=arm["policy_config"]["prefill"], matched_schedule_max_s=drift,
                        evidence="LOCKED_HELDOUT_ONLINE")


def oracle(raw, lock_path, lock, out, extra=()):
    all_locks=[(lock_path,lock),*((path,read(path)) for path in extra)]
    names=[name for _,entry in all_locks for name in entry["arms"]]
    if len(set(names))!=len(names):
        raise ValueError("Duplicate held-out arm name across locks.")
    observed=[verify_execution(raw,path,entry,arm)
              for path,entry in all_locks for arm in entry["arms"].values()]
    groups={}
    for r in observed:
        if r["evidence"]!="LOCKED_HELDOUT_ONLINE":
            continue
        key=(r["scenario"],tuple(r["same_gpu_set"]))
        groups.setdefault(key,{}).setdefault(r["tag"],[]).append(r)
    ranking=[]
    for (case,gpus),variants in sorted(groups.items()):
        measured={k:dict(goodput=median([r["slo_goodput"] for r in values]),
                         attainment=median([r["attainment"] for r in values]),
                         minimum_attainment=min(r["attainment"] for r in values),
                         starts=len(values)) for k,values in variants.items()}
        feasible={k:r for k,r in measured.items() if r["minimum_attainment"]>=.90}
        ceiling=max((v["goodput"] for v in feasible.values()),default=0.)
        for tag,r in measured.items():
            ranking.append(dict(scenario=case,gpus=gpus,tag=tag,scope="MEASURED_CANDIDATE_ORACLE",
                    available_candidates=len(measured),oracle_slo_goodput=ceiling or None,
                    relative_goodput_regret=(ceiling-r["goodput"])/ceiling if ceiling else None,
                    measurement_evidence="OFFLINE_ORACLE",**r))
    out.mkdir(parents=True)
    csv_write(out/"oracle_results.csv",ranking or [dict(scope="UNMEASURED")])
    write(out/"locked_execution.json",observed,compact=True)
    print("Locked arms scored",sum(r["evidence"]=="LOCKED_HELDOUT_ONLINE" for r in observed),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--agenda",type=Path)
    p.add_argument("--selection",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--emit",action="append",default=[])
    p.add_argument("--also-lock",type=Path,action="append",default=[])
    a=p.parse_args()
    if a.agenda:
        write(a.lock,seal(a.raw,read(a.agenda),a.selection))
        print("Lock SHA-256:",digest(a.lock),flush=True)
    else:
        content=read(a.lock)
        if a.emit:
            write(a.out,[arm_command(a.lock,content["arms"][name]) for name in a.emit])
        else:
            oracle(a.raw,a.lock,content,a.out,a.also_lock)


if __name__=="__main__":
    main()
