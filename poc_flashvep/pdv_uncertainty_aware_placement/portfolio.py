"""Buy native measurements under one live reservation, after freezing the shortlist."""

import argparse
import gzip
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic, time

from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.online import arrivals
from ..pdv_capacity_aware_placement.optimizer import group_rank, save, sha
from ..pdv_capacity_aware_placement.plans import arm, suite
from ..pdv_dense_motivation.collect import extract
from .signals import LADDER, rates, valid


METHODS=("fixed","uniform","halving","generic","queue","verifier","burst","long")


def validate(plan):
    if not plan["candidates"] or len(set(plan["candidates"]))!=len(plan["candidates"]):
        raise ValueError("Declare a unique ordered native shortlist.")
    if not all(re.fullmatch("[a-z0-9_]+",k) for k in plan["candidates"]):
        raise ValueError("Use simple candidate IDs.")
    if plan["method"] not in METHODS or not 0<plan["budget_gpu_s"]<=8*3600*6:
        raise ValueError("Declare one policy and a finite reserved GPU budget.")
    if not 0<plan["min_rung"]<=plan["max_rung"] or any(plan[k] not in LADDER for k in ("min_rung","max_rung")):
        raise ValueError("Declare standard fidelity rungs.")
    if not 0<=plan["scout_cost_gpu_s"]<plan["budget_gpu_s"]:
        raise ValueError("The charged scout cost counts against the same policy budget.")
    if not plan["params"]["manifest"].endswith(("_dev", "_scout", "_profile", "_dev_load512",
                                                "_dev_load1024","_profile_load512","_profile_load1024")):
        raise ValueError("A placement selection run may not use the final or confirmatory manifest.")
    return plan


def rung_limit(plan,wall,maximum):
    """Use the registered startup/warm/drain reserve before opening an arm."""
    params=plan["params"]
    times=arrivals(plan["arrival"],maximum,params["qps"],params["arrival_seed"])
    return max((n for n in LADDER if n<=maximum and times[n-1]+plan["overhead_reserve_s"]<=wall),default=0)


def outcome(root, key, sample, deadline):
    p=root/key/"candidate.json.gz"
    if not p.is_file():
        return None
    with gzip.open(p,"rt") as f:
        raw=json.load(f)
    info=extract(p,root)
    if info is None:
        return None
    rows=raw["rows"]
    good=[r for r in rows if valid(r) and r["final_ms"]<=1000*deadline]
    elapsed=info["duration_s"]
    qual=bool(info["warm"]["qualified"] and info["warm"]["shape_jit_qualified"])
    rec=raw["profile_receipt"]
    result=dict(key=key,path=str(p),sha256=sha(p),profile_sha256=rec["config_sha256"],
                count=len(rows),on_time=len(good),deadline_rate=len(good)/len(rows),
                correct_on_time=sum(r["correct"] for r in good),goodput=len(good)/elapsed,
                goodput_offered_normalized=raw["settings"]["qps"]*len(good)/len(rows),
                p95_ms=pct([r["final_ms"] for r in rows if valid(r)],.95),qualified=qual,
                feasible=qual and len(good)>=.9*len(rows),status="COLLECTED",
                reason=rec["checkpoints"][-1]["action"]["reason"],all_observations=rec["checkpoints"],
                startup_epoch=info["startup_epoch"],measure_start_epoch=info["measurement_epoch"],
                warm=info["warm"],duration_s=elapsed,
                declared_rung=sample["rung"],gpus=info["gpus"])
    if result["p95_ms"] is None:
        # A complete failure is not the fastest candidate.
        result["p95_ms"]=1e12
    return result


def ranking(records, *, normalize=False):
    known={}
    for r in records:
        if r["status"]!="COLLECTED":
            continue
        prior=known.get(r["key"])
        if not prior or (r["qualified"],r["count"])>(prior["qualified"],prior["count"]):
            known[r["key"]]=r
    result=list(known.values())
    if normalize:
        result=[dict(r,goodput_drained=r["goodput"],goodput=r["goodput_offered_normalized"]) for r in result]
    return group_rank(result)


def accept_incumbent(row):
    """Provisionally accept one credible probe, not certify sustained capacity."""
    if row.get("status")!="COLLECTED" or not row["feasible"] or row["count"]<128:
        return False
    observed=row["all_observations"]
    if len(observed)<3 or row["reason"]!="MATURED_DEADLINE_SUCCESS":
        return False
    # An early goodput screen may still miss a faster layout. Do not use a
    # growing or already-failed incumbent just to claim lower replay cost.
    windows=[rates(a,b) for a,b in zip(observed[-3:],observed[-2:])]
    growth=[r["outstanding_per_s"]/max(.001,r["offered_per_s"]) for r in windows]
    return max(growth)<=.20 and growth[-1]<=.10


def arm_window(plan,root,case,n, mode,timeout):
    params=dict(plan["params"])
    params["count"]=n
    extra=(*params.pop("extra",()),"--warm-open-loop","--arrival-kind",plan["arrival"],
           "--mix-frame-count",str(plan["max_rung"]))
    path=root/"profile.json"
    stop=dict(mode=mode,deadline_s=plan["deadline"],min_rung=min(plan["min_rung"],n),
              max_rung=n,**plan.get("stop_parameters",{}))
    save(path,stop)
    job=arm("candidate",plan["pair"],**params,extra=(*extra,"--prefix-config",str(path)))
    config=suite(plan["pair"],{case:plan["candidates"][case]},[job],port=plan["port"],
                settings=plan.get("runtime"))
    save(root/"suite.json",config)
    option=("launch","--root",str(root/"online"),"--gpus",",".join(map(str,plan["gpus"])),
            "--port",str(plan["port"]),"--suite",str(root/"suite.json"),"--manifests",plan["manifests"],
            "--model",plan["generator"],"--prm",plan["verifier"])
    cmd=[sys.executable,"-B","-m",__package__+".prefix_suite",*option]
    sample=dict(key=case,rung=n,mode=mode,planned_wall_s=timeout,command=cmd,
                started_epoch=time(),gpus=plan["gpus"])
    save(root/"command.json",sample)
    now=monotonic()
    with (root/"transcript.log").open("xb") as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            sample["child_exit"]=child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            sample["hard_timeout"]=True
            # Only the launcher created above receives the signal. Its native
            # suite owns and cleans up the worker sessions in its finally block.
            child.send_signal(signal.SIGTERM)
            sample["child_exit"]=child.wait(timeout=70)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=70)
            raise
    sample.update(wall_s=monotonic()-now,ended_epoch=time())
    sample["charge_gpu_s"]=len(plan["gpus"])*sample["wall_s"]
    if sample["child_exit"]==0:
        result=outcome(root/"online",case,sample,plan["deadline"])
    else:
        result=None
    sample["result"]=result or dict(key=case,status="FAILED_PROFILING_ATTEMPT")
    save(root/"result.json",sample)
    return sample


def run(plan, root):
    validate(plan)
    root.mkdir(parents=True,exist_ok=False)
    ranked=[]
    receipts=[]
    start=monotonic()
    g=len(plan["gpus"])
    budget=(plan["budget_gpu_s"]-plan["scout_cost_gpu_s"])/g
    mode=plan["method"]
    todo=list(plan["candidates"])[:plan.get("candidate_limit",3)]
    choices=todo.copy()
    skipped=[]
    tried=0
    early_incumbent=False
    def remain():
        return budget-(monotonic()-start)
    def probe(key, cap, allowed, style):
        nonlocal tried, ranked
        n=rung_limit(plan,allowed,cap)
        if n<32 or remain()<35:
            skipped.append(dict(key=key,why="INSUFFICIENT_REGISTERED_BUDGET",remaining_wall_s=remain()))
            return
        directory=root/f"attempt_{tried:02d}"
        directory.mkdir()
        # Allow cleanup within the portfolio's absolute reservation budget.
        result=arm_window(plan,directory,key,n,style,max(1.,remain()-25))
        tried+=1
        receipts.append(result)
        ranked=ranking([r["result"] for r in receipts],normalize=mode not in ("fixed","long"))
        print(key,n,result["result"]["status"],round(result["charge_gpu_s"],2),flush=True)
    for i,key in enumerate(todo):
        left=len(todo)-i
        wall=max(0.,remain()-30)
        if mode=="long":
            probe(key,plan["max_rung"],wall,"record")
            break
        if mode in ("fixed","halving"):
            probe(key,plan["min_rung"],wall,"record")
        elif mode=="uniform":
            probe(key,plan["max_rung"],wall/left,"record")
        else:
            # Preserve a short measurement for other promising candidates.
            floor=plan["overhead_reserve_s"]+plan["min_rung"]/plan["params"]["qps"]
            protected=min(left-1,1) if i==0 and plan.get("accept_safe_incumbent") else left-1
            probe(key,plan["max_rung"],max(wall/left,wall-floor*protected),mode)
            if (i==0 and plan.get("accept_safe_incumbent") and receipts
                    and accept_incumbent(receipts[0]["result"])):
                early_incumbent=True
                skipped.extend(dict(key=k,why="PROVISIONALLY_ACCEPTED_STABLE_INCUMBENT",
                                    remaining_wall_s=remain()) for k in todo[i+1:])
                break
    if mode=="halving" and ranked:
        top=ranked[:max(1,len(ranked)//2)]
        for i,row in enumerate(top):
            wall=max(0.,remain()-30)/(len(top)-i)
            n=rung_limit(plan,wall,plan["max_rung"])
            if n>row["count"]:
                probe(row["key"],n,wall,"record")
    if not ranked:
        picked=None
    elif mode in ("fixed","halving","uniform","long"):
        picked=ranked[0]["key"] if ranked[0]["feasible"] else None
    else:
        eligible=[r for r in ranked if r["feasible"]]
        # A final cap or another early stop is not proof of sustained
        # capacity. Rank on the measured finite-cohort objective, retain the
        # status of the last prefix for the held-out efficiency test.
        picked=eligible[0]["key"] if eligible else None
    reserved=(monotonic()-start)*g
    result=dict(scope="NATIVE_OPEN_LOOP_PROFILING_NOT_FINAL",method=mode,gpus=plan["gpus"],picked=picked,
        original_shortlist=choices,status="SELECTED" if picked else "NO_ELIGIBLE_MEASURED_CHOICE",
        ranking=ranked,attempts=receipts,skipped=skipped,reservation_gpu_s=reserved,
        accepted_incumbent_without_challenger=early_incumbent,
        scout_gpu_s=plan["scout_cost_gpu_s"],total_charged_gpu_s=reserved+plan["scout_cost_gpu_s"],
        cap_gpu_s=plan["budget_gpu_s"],within_cap=reserved+plan["scout_cost_gpu_s"]<=plan["budget_gpu_s"],
        evidence="Actual nested suite times include startup, warm-up, drain and failure. "
                 "Lease receipt adds scope overhead. A finite eligible choice is not sustainable by definition.")
    save(root/"choice.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    run(plan,a.out)


if __name__=="__main__":
    main()
