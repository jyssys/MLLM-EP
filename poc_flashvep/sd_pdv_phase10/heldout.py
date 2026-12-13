"""Evaluate frozen online arms. Keep policy choices apart from the oracle."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
from statistics import mean, median

import numpy as np

from ..sd_pdv_phase7.common import digest,origin,read,write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO,cases_output
from ..sd_pdv_phase8.summary import document_ci
from .headroom import verify_match
from .optimizer import decision_key
from .records import aggregate_result,cohort


def verify(raw, lock_path, lock, arm, case):
    out=raw/"runs"/arm["name"]
    receipt=out.with_suffix(".phase10.json")
    source=out/arm["layout"]/f"00_{arm['workload']}_0.json"
    if not source.exists() or not receipt.exists():
        return arm|{"evidence":"NOT_RUN"}
    checked=read(receipt)
    if (checked["lock_sha256"]!=digest(lock_path) or checked["args"]!=arm["argv"] or
            checked["source_sha256"]!=lock["source_sha256"] or checked["epoch"]<=lock["sealed_epoch"]):
        raise ValueError(f"Execution receipt differs from its lock: {arm['name']}")
    raw_data=read(source)
    if not raw_data.get("summary") or not raw_data.get("rows"):
        return arm|dict(evidence="HOLD_SERVING",blocked_status=raw_data.get("status"),
                        source=str(source),source_sha256=digest(source))
    r=cohort(source,split="test")
    c=case["case"]
    rows=r["rows"]
    if ([a[9] for a in rows]!=c["prompt_hashes"] or r["same_gpu_set"]!=arm["gpus"] or
            r["method"]!=arm["method"] or r["k"]!=arm["k"]):
        raise ValueError(f"Held-out prompts, GPUs, or configuration differ: {arm['name']}")
    drift=max(abs((r[4]-rows[0][4])-a) for r,a in zip(rows,c["arrival_schedule"],strict=True))
    if drift>2e-6:
        raise ValueError(f"The matched arrival trace changed: {arm['name']}")
    scores=aggregate_result(r,SLO(**c["slo"]))
    q=r["elapsed_queue"]
    scores.update({key:q.get(key) for key in (
        "arrival_window_s","queue_growth_req_s","queue_screen_pass","mean_outstanding",
        "p95_outstanding","output_p50","output_p95","input_p50","input_p95",
        "achieved_steady_req_s","stage_waiting","incomplete_queue_scrapes","sampled_gpu_state",
        "ttft_ms_p50","ttft_ms_p99","tpot_ms_p50","tpot_ms_p99","e2e_ms_p50","e2e_ms_p99")})
    trace=out.with_suffix(".dispatch.log")
    if trace.is_file():
        ready=re.search(rf"^{r['method']} {r['k']} {re.escape(r['layout'])} READY ([0-9.]+)$",
                        trace.read_text(errors="replace"),re.M)
        if ready:
            scores["server_ready_seconds"]=float(ready[1])
    return scores | dict(name=arm["name"],case=arm["case"],repeat=arm["repeat"],
                         decisions=arm["decisions"],matched_schedule_max_s=drift,
                         evidence="LOCKED_HELDOUT_ONLINE")


def score_groups(rows, case):
    groups=defaultdict(list)
    for r in rows:
        if r["evidence"]=="LOCKED_HELDOUT_ONLINE":
            groups[r["k"],r["layout"]].append(r)
    minimum=case["slo"].get("minimum",.90)
    answer={}
    for key, g in groups.items():
        x={f:median([r[f] for r in g if r.get(f) is not None]) for f in (
            "attainment","goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95",
            "request_burst_p95_ms_p95","tok_s") if any(r.get(f) is not None for r in g)}
        answer[key]=x|dict(k=key[0],layout=key[1],starts=len(g),
                           complete_repeats=len(g)==case.get("repeats",1),
                           eligible=min(r["attainment"] for r in g)>=minimum,
                           min_attainment=min(r["attainment"] for r in g),
                           offered=sum(r["offered"] for r in g),
                           attaining=sum(r["attaining"] for r in g),
                           observed=[r["name"] for r in g])
    return answer


def analyze(rows, cases):
    by_case=defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    predictions=[]
    choices=[]
    oracles=[]
    deltas=[]
    for label,pred in cases.items():
        c=pred["case"]
        grouped=score_groups(by_case[label],c)
        matching=[r for r in grouped.values() if r["eligible"] and r["complete_repeats"]]
        best=max(matching,key=lambda v:(v["goodput"],-v["tpot_ms_p95"]),default=None)
        for v in grouped.values():
            oracles.append(v|dict(case=label,scope="OFFLINE_MEASURED_CANDIDATE_ORACLE",
                measured_candidates=len(grouped),qualified_candidates=pred["candidate_count"],
                candidates_with_complete_repeats=sum(x["complete_repeats"] for x in grouped.values()),
                oracle_goodput=best["goodput"] if best else None,
                regret=(1-v["goodput"]/best["goodput"]
                        if best and v["eligible"] and v["complete_repeats"] else None)))
        for name, policy in pred["decisions"].items():
            picked=policy["best_effort"]
            k=decision_key(policy)
            actual=grouped.get(k,{})
            for rank,r in enumerate(sorted(policy["ranking"],key=lambda x:-x["predicted_goodput"]),start=1):
                observation=grouped.get((r["k"],r["layout"]),{})
                data={f"actual_{x}":observation.get(x) for x in (
                    "goodput","attainment","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95",
                    "request_burst_p95_ms_p95","complete_repeats","eligible")}
                predictions.append(r|data|dict(case=label,policy=name,rank=rank,
                    selected=(r["k"],r["layout"])==k,regime="FROZEN_PREDICTION_VS_MEASUREMENT"))
            if picked:
                choices.append(picked|actual|{"policy":name,"case":label,"status":policy["status"],
                    "actual_scope":"LOCKED_HELDOUT_ONLINE" if actual else "NOT_RUN",
                    "oracle_goodput":best["goodput"] if best else None,
                    "oracle_k":best["k"] if best else None,"oracle_layout":best["layout"] if best else None,
                    "oracle_near":(actual["eligible"] and actual["goodput"]>=.95*best["goodput"])
                        if best and actual.get("complete_repeats") else None,
                    "oracle_regret":1-actual["goodput"]/best["goodput"]
                    if best and actual.get("eligible") and actual.get("complete_repeats") else None})
        comparator=decision_key(pred["decisions"].get("C7",{}))
        method=decision_key(pred["decisions"].get("C8",{}))
        if comparator not in grouped or method not in grouped:
            continue
        x,y=grouped[comparator],grouped[method]
        def relative(f):
            return (y[f]/x[f]-1) if y.get(f) is not None and x.get(f) else None
        safety=[relative("ttft_ms_p95"),relative("e2e_ms_p95"),relative("tok_s")]
        deltas.append(dict(case=label,c7=comparator,c8=method,identical_arm=comparator==method,
            c7_feasible=x["eligible"],c8_feasible=y["eligible"],
            old_goodput=x["goodput"],ours_goodput=y["goodput"],goodput_change=relative("goodput"),
            tpot_p95_change=relative("tpot_ms_p95"),ttft_p95_change=safety[0],
            e2e_p95_change=safety[1],throughput_change=safety[2],
            latency_throughput_guard=(max(safety[:2])<=.05 and safety[2]>=-.05
                                      if all(s is not None for s in safety) else None),
            complete_repeats=x["complete_repeats"] and y["complete_repeats"]))
    return predictions,choices,oracles,deltas


def paired_starts(rows,cases):
    by_arm={(r["case"],r["repeat"],r["k"],r["layout"]):r for r in rows
            if r["evidence"]=="LOCKED_HELDOUT_ONLINE"}
    for label,p in cases.items():
        base=decision_key(p["decisions"].get("C7",{}))
        new=decision_key(p["decisions"].get("C8",{}))
        if not base or not new:
            continue
        contract=SLO(**p["case"]["slo"])
        for i in range(1,p["case"].get("repeats",1)+1):
            a,b=(by_arm.get((label,i,*x)) for x in (base,new))
            if not a or not b:
                continue
            u,v=[cohort(Path(x["path"]),split="test")["rows"] for x in (a,b)]
            documents=[origin(r) for r in read(Path(a["path"]))["rows"]]
            def mask(x):
                return contract.pass_vector(cases_output(x), np.asarray([r[1] for r in x]),
                                            np.asarray([r[6] for r in x],dtype=bool))
            x,y=mask(u),mask(v)
            vec=[dict(document=d,delta=int(z)-int(w)) for d,w,z in zip(documents,x,y,strict=True)]
            fields={f"{m}_p95_difference":b[f"{m}_p95"]-a[f"{m}_p95"]
                    for m in ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms")
                    if a.get(f"{m}_p95") is not None and b.get(f"{m}_p95") is not None}
            for j,m in enumerate(("ttft","tpot","e2e","positive_gap")):
                pvec=[dict(document=d,delta=r[7][j]-l[7][j]) for d,l,r in zip(documents,u,v,strict=True)
                      if l[6] and r[6] and l[7][j] is not None and r[7][j] is not None]
                fields[f"{m}_paired_delta_mean_ms"]=mean(r["delta"] for r in pvec) if pvec else None
                fields[f"{m}_paired_delta_ci95_ms"]=document_ci(pvec,lambda r:r["delta"])
                fields[f"{m}_pairs"]=len(pvec)
            yield dict(case=label,repeat=i,observed_requests=len(vec),unique_documents=len(set(documents)),
                identical_arm=base==new,base=base,new=new,attainment_difference=mean(r["delta"] for r in vec),
                attainment_difference_ci95=document_ci(vec,lambda r:r["delta"]),
                baseline_goodput=a["goodput"],new_goodput=b["goodput"],**fields)


def accuracy(predictions, choices):
    bypolicy=defaultdict(list)
    for r in predictions:
        if r.get("actual_complete_repeats"):
            bypolicy[r["policy"]].append(r)
    for policy,rs in sorted(bypolicy.items()):
        d=[r for r in choices if r["policy"]==policy and r.get("complete_repeats")]
        near=[r["oracle_near"] for r in d if r["oracle_near"] is not None]
        regret=[r["oracle_regret"] for r in d if r["oracle_regret"] is not None]
        valid_truth=[r for r in d if r["oracle_k"] is not None]
        feasible=[r for r in d if r["status"]=="PREDICTED_FEASIBLE"]
        tp=sum(r["predicted_attainment"]>=.90 and r["actual_eligible"] for r in rs)
        pp=sum(r["predicted_attainment"]>=.90 for r in rs)
        ap=sum(r["actual_eligible"] for r in rs)
        metrics=dict(policy=policy,evaluated_predictions=len(rs),executed_case_choices=len(d),
            actual_eligible=sum(r["eligible"] for r in d),predicted_feasible=len(feasible),
            false_feasible=sum(not r["eligible"] for r in feasible),
            near_oracle=sum(near),near_oracle_denominator=len(near),
            exact_allocation=sum(r["layout"]==r["oracle_layout"] for r in valid_truth),
            exact_k=sum(r["k"]==r["oracle_k"] for r in valid_truth),
            exact_joint=sum((r["k"],r["layout"])==(r["oracle_k"],r["oracle_layout"]) for r in valid_truth),
            oracle_denominator=len(valid_truth),median_regret=median(regret) if regret else None,
            candidate_feasibility_precision=tp/pp if pp else None,candidate_feasibility_recall=tp/ap if ap else None,
            candidate_predicted_feasible=pp,candidate_actual_feasible=ap,candidate_true_feasible=tp)
        for predict, actual in (("predicted_goodput","goodput"),("predicted_attainment","attainment"),
                ("ttft_p95_ms","ttft_ms_p95"),("tpot_p95_ms","tpot_ms_p95"),("e2e_p95_ms","e2e_ms_p95"),
                ("burst_p95_ms","request_burst_p95_ms_p95")):
            pairs=[(r.get(predict), r.get("actual_"+actual)) for r in rs]
            error=[abs(x-y) for x,y in pairs if x is not None and y is not None]
            metrics[actual+"_mae"]=mean(error) if error else None
        yield metrics


def sensitivity(arms):
    for arm in arms:
        if arm["evidence"]!="LOCKED_HELDOUT_ONLINE":
            continue
        r=cohort(Path(arm["path"]),split="test")
        rows=r["rows"]
        values=cases_output(rows)
        caps=np.asarray([u[1] for u in rows])
        complete=np.asarray([u[6] for u in rows],dtype=bool)
        seconds=r["summary"]["first_arrival_to_drain_s"]
        for head,tail,gap in product((500,1000,2000,5000),(5,10,20,33),(50,100,150)):
            slo=SLO(ttft_ms=head,tpot_ms=tail,burst_ms=gap)
            n=int(slo.pass_vector(values,caps,complete).sum())
            x=n/len(rows)
            yield dict(case=arm["case"],name=arm["name"],k=arm["k"],layout=arm["layout"],
                repeat=arm["repeat"],ttft_slo_ms=head,tpot_slo_ms=tail,burst_slo_ms=gap,
                offered=len(rows),attaining=n,attainment=x,slo_goodput=n/seconds,
                eligible_85=x>=.85,eligible_90=x>=.90,eligible_95=x>=.95,
                scope="OFFLINE_SLO_SENSITIVITY_NO_RESELECTION")


def replication(raw):
    """Report post-discovery, fixed-choice checks outside the selector score."""
    manifest=raw/"g4_generation_replication.json"
    if not manifest.is_file():
        return []
    plan=read(manifest)
    seal=Path(plan["seal"])
    if digest(seal)!=plan["seal_sha256"]:
        raise ValueError("The replication references a changed discovery lock.")
    lock=read(seal)
    source=seal.with_name("predictions.json")
    if digest(source)!=lock["predictions_sha256"]:
        raise ValueError("The replication case does not match its original prediction.")
    contract=SLO(**read(source)[plan["case"]]["case"]["slo"])
    later=defaultdict(list)
    original={}
    output=[]
    for run in plan["runs"]:
        fixed=lock["arms"][run["original_name"]]
        out=raw/"runs"/run["name"]
        if fixed["case"]!=plan["case"] or fixed["gpus"]!=plan["gpus"]:
            raise ValueError("The control is outside the frozen replication scope.")
        args=fixed["argv"].copy()
        args[3]=str(out)
        for option in ("--seed","--port"):
            args[args.index(option)+1]=run["args"][run["args"].index(option)+1]
        if args[4:]!=run["args"] or digest(Path(fixed["bank"]))!=fixed["bank_sha256"]:
            raise ValueError("A replication input changed beyond seed, port or output address.")
        native=out/fixed["layout"]/f"00_{fixed['workload']}_0.json"
        if fixed["name"] not in original:
            src=Path(fixed["argv"][3])/fixed["layout"]/native.name
            if src.is_file() and read(src).get("summary"):
                original[fixed["name"]]=cohort(src,split="test")
        key=dict(name=run["name"],repeat=run["repeat"],k=fixed["k"],layout=fixed["layout"],
                 frozen_case=fixed["case"],replication_sha256=digest(manifest),
                 scope="POST_DISCOVERY_FIXED_CHOICES_NO_RESELECTION")
        if not native.is_file():
            output.append(key|dict(evidence="NOT_RUN"))
            continue
        receipt=read(out.with_suffix(".phase10.json"))
        if (receipt["args"]!=args or receipt["source_sha256"]!=lock["source_sha256"]
                or receipt["epoch"]<=plan["created_epoch"]):
            raise ValueError("The actual replication command differs.")
        if not read(native).get("summary"):
            output.append(key|dict(evidence="HOLD_SERVING",source=str(native)))
            continue
        r=cohort(native,split="test")
        if r["same_gpu_set"]!=plan["gpus"] or r["k"]!=fixed["k"]:
            raise ValueError("The runtime did not use its fixed physical configuration.")
        later[run["repeat"]].append(r)
        output.append(aggregate_result(r,contract)|key|dict(evidence="MEASURED_FIXED_CHOICES"))
    for r in original.values():
        output.append(aggregate_result(r,contract)|dict(name=r["name"],repeat=1,
            frozen_case=plan["case"],evidence="ORIGINAL_FROZEN_SINGLE_START",
            scope="INITIAL_HELDOUT_DISCOVERY"))
    for rs in later.values():
        verify_match(rs)
    return output


def sustained_control(raw):
    """Keep an added fixed-K control outside the original selector ranking."""
    path=raw/"eagle_sustained_control.json"
    if not path.is_file():
        return []
    check=read(path)
    lock_file=Path(check["seal"])
    if digest(lock_file)!=check["seal_sha256"]:
        raise ValueError("The supplemental control seal changed.")
    lock=read(lock_file)
    x=lock["arms"][check["source_arm"]]
    out=raw/"runs"/check["run"]["name"]
    cmd=x["argv"].copy()
    cmd[3]=str(out)
    cmd[cmd.index("--layouts")+1]="2p_1dv"
    pos=check["run"]["args"].index("--port")
    cmd[cmd.index("--port")+1]=check["run"]["args"][pos+1]
    if (cmd[4:]!=check["run"]["args"] or x["gpus"]!=check["gpus"] or
            digest(Path(x["bank"]))!=x["bank_sha256"]):
        raise ValueError("The supplemental control differs beyond its registered layout or port.")
    candidate=out/"2p_1dv"/f"00_{x['workload']}_0.json"
    if not candidate.is_file():
        return [dict(name=out.name,evidence="NOT_RUN",scope=check["scope"])]
    r=read(out.with_suffix(".phase10.json"))
    if r["args"]!=cmd or r["source_sha256"]!=lock["source_sha256"] or r["epoch"]<=check["epoch"]:
        raise ValueError("The supplemental control command or source differs.")
    if not read(candidate).get("summary"):
        return [dict(name=out.name,evidence="HOLD_SERVING",scope=check["scope"],source=str(candidate))]
    kept=[]
    for y in lock["arms"].values():
        if y["case"]!=check["case"]:
            continue
        ar=Path(y["argv"][3])/y["layout"]/candidate.name
        if ar.is_file() and read(ar).get("summary"):
            kept.append(cohort(ar,split="test"))
    core=cohort(candidate,split="test")
    verify_match([*kept,core])
    if core["same_gpu_set"]!=check["gpus"] or core["k"]!=5:
        raise ValueError("The control did not use its registered physical configuration.")
    frozen=lock_file.with_name("predictions.json")
    if digest(frozen)!=lock["predictions_sha256"]:
        raise ValueError("The original SLO contract changed.")
    contract=SLO(**read(frozen)[check["case"]]["case"]["slo"])
    return [aggregate_result(row,contract)|dict(scope=check["scope"],
            evidence="MEASURED_SUPPLEMENTAL_CONTROL" if row is core else "ORIGINAL_FROZEN_MEASUREMENT",
            supplemental=row is core,control_manifest_sha256=digest(path))
            for row in [*kept,core]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--sealed",required=True,type=Path,action="append")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    cases={}
    arms=[]
    for s in a.sealed:
        lock_path=s/"selection_lock.json"
        lock=read(lock_path)
        pred=s/"predictions.json"
        if digest(pred)!=lock["predictions_sha256"]:
            raise ValueError("Prediction hash differs from selection lock.")
        selected=read(pred)
        if cases.keys() & selected.keys():
            raise ValueError("A held-out case occurs in two locks.")
        cases.update(selected)
        arms.extend(verify(a.raw,lock_path,lock,arm,selected[arm["case"]]) for arm in lock["arms"].values())
    prediction,choices,oracle,deltas=analyze(arms,cases)
    accuracy_rows=list(accuracy(prediction,choices))
    pairs=list(paired_starts(arms,cases))
    a.out.mkdir()
    for name,data in (("heldout_online_serving",arms),("prediction_results",prediction),
                      ("method_ablation",choices),("oracle_results",oracle),("incremental_method",deltas),
                      ("paired_policy_starts",pairs),("prediction_accuracy",accuracy_rows),
                      ("heldout_slo_sensitivity",list(sensitivity(arms))),
                      ("joint_k_replication",replication(a.raw)),
                      ("sustained_fixed_k_control",sustained_control(a.raw)),
                      ("history_comparison",[r for r in accuracy_rows if r["policy"].startswith("history_")]),
                      ("selection_cost",[dict(case=k,candidates=v["candidate_count"],
                            prediction_seconds=v["predict_seconds"],
                            observed_ready_seconds=[r["server_ready_seconds"] for r in arms
                                if r["case"]==k and "server_ready_seconds" in r],
                            scope="Selection time includes the reported internal policy variants. "
                                  "Ready times are independent Native starts.")
                            for k,v in cases.items()])):
        csv_write(a.out/f"{name}.csv",data or [{"evidence":"NOT_RUN"}])
    write(a.out/"heldout_accounting.json",dict(registered=len(arms),
          measured=sum(r["evidence"]=="LOCKED_HELDOUT_ONLINE" for r in arms),
          same_arm_count=sum(r["identical_arm"] for r in deltas),deltas=deltas))
    print("Sealed measured arms",sum(r["evidence"]=="LOCKED_HELDOUT_ONLINE" for r in arms),
          "of",len(arms),flush=True)


if __name__=="__main__":
    main()
