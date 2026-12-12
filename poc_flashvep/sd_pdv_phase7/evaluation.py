"""Score only online receipts that follow a sealed candidate decision."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .candidate_registry import Layout, native_layout, physical_plan
from .common import digest, read, write
from .history_dataset import observation, validate_profile
from .latency_predictor import METRICS, SLO, cases_output, measured


def online_diagnostics(data,full,slo,arrival_window):
    stage=defaultdict(list)
    zero=data["zero"]
    lo,hi=.30*arrival_window,.95*arrival_window
    for sample in data.get("queue",()):
        totals=defaultdict(float)
        timestamps=defaultdict(list)
        for worker in sample:
            if "role" not in worker or "time" not in worker:
                continue
            role=worker["role"]
            for line in worker.get("lines",()):
                if line.startswith("vllm:num_requests_waiting{"):
                    # Sum each worker's gauge in a single scrape, not across time.
                    totals[role]+=float(line.rsplit(" ",1)[-1])
                    timestamps[role].append(worker["time"]-zero)
        for r,value in totals.items():
            stage[r].append((min(timestamps[r]),value))
    peak={r:max(v for _,v in series) for r,series in stage.items()}
    growth={}
    for r,series in stage.items():
        steady=[(t,v) for t,v in series if lo<=t<=hi]
        if len(steady)>=5:
            x,y=np.asarray(steady).T
            x=x-x.mean()
            if x@x>0:
                growth[r]=float(x@y/(x@x))
    rows=full["rows"]
    values=cases_output(rows)
    caps=np.asarray([r[1] for r in rows])
    complete=np.asarray([r[6] for r in rows],dtype=bool)
    pass_mask=slo.pass_vector(values,caps,complete)
    limits=(slo.ttft_ms,slo.tpot_ms,slo.e2e_slack_ms+caps*slo.e2e_per_cap_ms,slo.burst_ms)
    why={m:int(np.count_nonzero(complete & ~(values[:,i]<=cap)))
         for i,(m,cap) in enumerate(zip(METRICS,limits,strict=True))}
    if not slo.consider_burst:
        why.pop("request_burst_p95_ms")
    why["incomplete"]=int(np.count_nonzero(~complete))
    segments=[]
    if len(rows)>=512:
        for idx in np.array_split(np.arange(len(rows)),4):
            segments.append(dict(offered=len(idx),passed=int(pass_mask[idx].sum()),
                                 completed=sum(rows[i][6] for i in idx)))
    return dict(queue_peak=peak,queue_growth_req_s=growth,ordered_arrival_quartiles=segments,
                nonexclusive_slo_failures=why)


def read_arms(raw,lock_sha,cases,locked_at,*,receipt_files=None):
    results=[]
    excluded=[]
    files=(raw/"runs").glob("b_eval_*.deployment.json") if receipt_files is None else receipt_files
    for receipt in sorted(files):
        r=read(receipt)
        name=receipt.name.removesuffix(".deployment.json")
        target=receipt.with_name(name)
        c=cases[r["case"]]
        if r.get("lock_sha256")!=lock_sha or r["epoch"]<locked_at:
            raise RuntimeError("Online arm does not follow the evaluated lock.")
        labels=r["args"][r["args"].index("--layouts")+1].split(",")
        # Input is read only here, after all choices for this experiment exist.
        bank=read(c["bank"])
        expected=bank["rows"][c["warm"]:c["warm"]+c["n"]]
        for label in labels:
            folder=target/label
            path=folder/f"00_{c['workload']}_0.json"
            key=dict(case=c["case"],group=r["group"],layout=label,repeat=r["repeat"],file=str(path))
            if not path.is_file():
                excluded.append(key|dict(reason="Missing serving receipt."))
                continue
            try:
                n,plan=physical_plan(folder/"plan.json")
                physical={int(gpu) for s in plan["servers"] for gpu in s.get("target_physical_gpus",[s["gpu"]])}
                physical.update(int(s["draft_physical_gpu"]) for s in plan["servers"]
                                if s.get("draft_physical_gpu") is not None)
                if sorted(physical)!=sorted(c["gpus"]):
                    raise ValueError("Exact GPU budget or physical IDs differ from the receipt.")
                expected_config=("ar",0) if r["group"]=="ar" else (c["method"],c["k"])
                if (plan["start_epoch"]<r["epoch"] or plan["layout"]!=label
                        or (plan["method"],plan["k"])!=expected_config):
                    raise ValueError("Runtime plan order or layout differs from the receipt.")
                validate_profile(plan)
                data=read(path)
                if data.get("manifest_sha256")!=c["bank_sha256"] or data.get("qps")!=c["qps"]:
                    raise ValueError("Input bank or offered rate differs from the lock.")
                rows=data.get("rows") or []
                if len(rows)!=c["n"] or len(expected)!=c["n"]:
                    raise ValueError("The offered cohort is not the locked size.")
                if any(v["prompt_sha256"]!=e["prompt_sha256"] for v,e in zip(rows,expected,strict=True)):
                    raise ValueError("Prompt order differs from the lock.")
                when=np.asarray([x["scheduled"]-data["zero"] for x in rows])
                if not np.allclose(when,c["arrival_schedule"],rtol=0,atol=2e-6):
                    raise ValueError("Physical launch used a different scheduled arrival trace.")
                data=data|{"arrival":c["arrival"]}
                layout=Layout(label,c["budget"],"PV/D") if r["group"]=="external" else native_layout(label,n)
                full=observation(data,plan,layout,path,{e["prompt_sha256"]:e["domain"] for e in expected},
                                 evaluation=True)
                slo=SLO(**c["slo"])
                score=measured(full,slo)
                raw_score=measured(full)
                memory_path=folder/"device_memory.json"
                memory=read(memory_path) if memory_path.is_file() else {}
                peaks={}
                for sample in memory.get("rows",()):
                    gpu=str(sample["gpu"])
                    peaks[gpu]=max(peaks.get(gpu,0),sample["memory_used_bytes"])
                operational=online_diagnostics(data,full,slo,c["arrival_window_s"])
                results.append(key|dict(method=data["method"],k=data["k"],budget=c["budget"],qps=c["qps"],
                    family=layout.family,workload=c["workload"],priority=c["priority"],n=c["n"],
                    start_epoch=plan["start_epoch"],start_hash=digest(folder/"plan.json"),
                    startup_and_warm_s=(data["zero"]+data["epoch_minus_monotonic"]-plan["start_epoch"])
                        if "epoch_minus_monotonic" in data else None,
                    arrival_window_s=c["arrival_window_s"],unique_prompts=c["unique_prompts"],
                    arm=full,measured=score|dict(drain_s=data["summary"]["first_arrival_to_drain_s"]
                                 -c["arrival_window_s"]),default=raw_score,peak_memory=peaks,
                    operational=operational))
            except (KeyError,TypeError,ValueError,FileNotFoundError) as exc:
                excluded.append(key|dict(reason=str(exc)))
    key_of=lambda r:(r["case"],r["group"],r["repeat"],r["layout"])
    retained={key_of(r):r["file"] for r in results}
    for row in excluded:
        if key_of(row) in retained:
            row["replacement_receipt"]=retained[key_of(row)]
    return results,excluded


def median(seq):
    return float(np.median(seq)) if seq else None


def summarize_configs(rows,cases):
    groups=defaultdict(list)
    for r in rows:
        groups[r["case"],r["group"],r["layout"]].append(r)
    results=[]
    for (case,group,layout),arms in sorted(groups.items()):
        a=arms[0]
        c=cases[case]
        indices=[r["repeat"] for r in arms]
        unique=len(set(indices))==len(indices)
        if not unique:
            raise ValueError("Duplicate serving receipts for a registered independent start.")
        expected=c["repeats"] if group=="native" else 1
        passed=sum(r["measured"]["attainment"]>=c["slo"]["minimum"] for r in arms)
        stat={k:{p:median([v for r in arms
                           if (v:=(r["arm"]["summary"].get(k) or {}).get(p)) is not None])
                 for p in ("p50","p95","p99")} for k in (*METRICS,"inter_emission_ms")}
        att=median([r["measured"]["attainment"] for r in arms])
        gp=median([r["measured"]["goodput"] for r in arms])
        observed=[r for arm in arms for r in arm["arm"]["rows"] if r[6]]
        spec=[r[8] for r in observed if r[8]]
        q=lambda s:np.quantile(s,(.50,.95)).tolist() if s else [None,None]
        results.append(dict(case=case,group=group,budget=a["budget"],layout=layout,family=a["family"],
            method=a["method"],k=a["k"],workload=a["workload"],qps=a["qps"],priority=a["priority"],
            starts=len(arms),expected_starts=expected,all_registered_starts=len(arms)>=expected,
            eligible=passed==len(arms),eligible_starts=passed,attainment=att,goodput=gp,
            goodput_per_gpu=gp/a["budget"],slo_counts=[r["measured"]["slo_count"] for r in arms],
            total_offered=sum(r["n"] for r in arms),
            total_completion=sum(r["arm"]["summary"]["completed"] for r in arms),
            completion_rate=sum(r["arm"]["summary"]["completed"] for r in arms)/sum(r["n"] for r in arms),
            actual_arrival_s=a["arrival_window_s"],latency=stat,
            arrival_to_drain_median_s=median([r["arm"]["summary"]["first_arrival_to_drain_s"] for r in arms]),
            startup_and_warm_median_s=median([r["startup_and_warm_s"] for r in arms
                                             if r["startup_and_warm_s"] is not None]),
            physical_peak_bytes={gpu:max(r["peak_memory"].get(gpu,0) for r in arms)
                                 for gpu in {g for r in arms for g in r["peak_memory"]}},
            operational_by_start=[dict(repeat=r["repeat"],**r["operational"]) for r in arms],
            input_tokens_p50_p95=q([r[0] for r in observed]),
            actual_output_tokens_p50_p95=q([r[5] for r in observed]),
            accepted_draft_fraction=sum(r[2] for r in spec)/sum(r[1] for r in spec)
                if spec and sum(r[1] for r in spec)>0 else None,
            verify_rounds_per_committed=sum(r[8][0] for r in observed if r[8])/
                max(1,sum(r[5] for r in observed if r[8])) if spec else None,
            committed_tok_s=median([r["arm"]["summary"]["output_tok_s"] for r in arms])))
    return results


def results_for_lock(cases,actual):
    by_case=defaultdict(list)
    for a in actual:
        by_case[a["case"]].append(a)
    choices=[]
    prediction=[]
    regions=[]
    for name,c in cases.items():
        done=by_case[name]
        native={a["layout"]:a for a in done if a["group"]=="native"}
        measured_layouts={r["layout"] for r in done if r["group"]=="native"}
        planned={r["name"] for r in c["candidate_layouts"]}
        eligible=[r for r in native.values() if r["eligible"] and r["all_registered_starts"]]
        oracle=max(eligible,key=lambda r:r["goodput"],default=None)
        full_oracle=bool(planned) and all(n in native and native[n]["all_registered_starts"] for n in planned)
        regions.append(dict(case=name,native_planned=len(planned),native_measured=len(measured_layouts),
                            oracle_layout=oracle["layout"] if oracle else None,
                            oracle_goodput=oracle["goodput"] if oracle else None,
                            oracle_scope="FULL_MEASURED_CANDIDATE_SET" if full_oracle else "LIMITED",
                            eligible_layouts=sorted(a["layout"] for a in eligible)))
        for model,d in c["predictions"].items():
            for item in d["ranking"]:
                a=native.get(item["layout"])
                if not a:
                    continue
                prediction.append(dict(case=name,budget=c["budget"],model=model,layout=item["layout"],
                    predicted_attainment=item["slo_attainment"],actual_attainment=a["attainment"],
                    predicted_goodput=item["slo_goodput"],actual_goodput=a["goodput"],
                    predicts_feasible=item["slo_attainment"]>=d["objective"]["minimum"],
                    actual_feasible=a["eligible"],predicted=item["prediction"],observed=a["latency"]))
            best_effort=d["best_effort"]
            a=native.get(best_effort)
            delta=None if not a or not oracle else (oracle["goodput"]-a["goodput"])/max(1e-9,oracle["goodput"])
            top=sorted(d["ranking"],key=lambda s:(
                s["slo_attainment"]>=d["objective"]["minimum"],s["slo_goodput"]),reverse=True)[:3]
            choices.append(dict(case=name,policy=model,layout=best_effort,status=d["status"],
                predicted_selection=d["selected"],oracle_layout=oracle["layout"] if oracle else None,
                oracle_goodput=oracle["goodput"] if oracle else None,
                goodput_regret=delta,near_optimal=bool(a and a["eligible"] and oracle and delta<=.05),
                oracle_scope="FULL_MEASURED_CANDIDATE_SET" if full_oracle else "LIMITED",
                family_correct=(a["family"]==oracle["family"] if a and oracle else None),
                exact_oracle_match=(a["layout"]==oracle["layout"] if a and oracle else None),
                top3_oracle_hit=(oracle["layout"] in {v["layout"] for v in top} if oracle else None),
                actual=a))
        for baseline,layout in c["baseline_selection"].items():
            typ="ar" if baseline.startswith("B9") else "external" if baseline=="B8" else "native"
            a=next((v for v in done if v["layout"]==layout and v["group"]==typ),None)
            choices.append(dict(case=name,policy=baseline,layout=layout,status="FROZEN_BASELINE",
                                actual=a))
    return choices,prediction,regions


def metrics(predictions):
    out={}
    for protocol,arr in group_predictions(predictions).items():
        y=np.asarray([p["actual_attainment"] for p in arr])
        x=np.asarray([p["predicted_attainment"] for p in arr])
        f=np.asarray([p["actual_feasible"] for p in arr])
        g=np.asarray([p["predicts_feasible"] for p in arr])
        joint=np.count_nonzero(f & g)
        labels={}
        for m in METRICS:
            pe=[abs(p["predicted"][m]["p95"]-p["observed"][m]["p95"])/p["observed"][m]["p95"]
                for p in arr if p["observed"][m]["p95"]]
            labels[m]=median(pe)
        out[protocol]=dict(n=len(arr),attainment_mae=float(np.mean(abs(x-y))),
            false_feasible=int(np.count_nonzero(g & ~f)),predicted_feasible=int(g.sum()),
            precision=float(joint/max(1,g.sum())),recall=float(joint/max(1,f.sum())),
            goodput_mae=float(np.mean([abs(p["predicted_goodput"]-p["actual_goodput"]) for p in arr])),
            median_p95_relative_error=labels)
    return out


def group_predictions(pred):
    table=defaultdict(list)
    for a in pred:
        table[a["model"]].append(a)
    return table


def summarize_policies(choices,cases):
    result={}
    for policy in sorted({r["policy"] for r in choices if r["policy"].startswith("M")}):
        by_scope=defaultdict(list)
        for row in (r for r in choices if r["policy"]==policy):
            c=cases[row["case"]]
            by_scope["all"].append(row)
            by_scope["default_slo" if SLO(**c["slo"])==SLO() else "alternate_slo"].append(row)
            if c["arrival_window_s"]>=180:
                by_scope["sustained"].append(row)
        reports={}
        for scope,rows in by_scope.items():
            started=[r for r in rows if r["actual"] and r["actual"]["all_registered_starts"]]
            qualify=[r for r in started if r["actual"]["eligible"]]
            oracle=[r for r in started if r["oracle_layout"] is not None]
            eligible_regret=[r["goodput_regret"] for r in oracle if r["actual"]["eligible"]]
            reports[scope]=dict(registered=len(rows),measured=len(started),
                predicted_feasible=sum(r["predicted_selection"] is not None for r in rows),
                observed_eligible=len(qualify),oracle_comparable=len(oracle),
                oracle_full=sum(r["oracle_scope"]=="FULL_MEASURED_CANDIDATE_SET" for r in oracle),
                near_optimal=sum(r["near_optimal"] for r in oracle),
                family_oracle_matches=sum(r["family_correct"] for r in oracle),
                topology_oracle_matches=sum(r["exact_oracle_match"] for r in oracle),
                oracle_top3_hits=sum(r["top3_oracle_hit"] for r in oracle),
                feasible_regret_median=median(eligible_regret),
                feasible_regret_cases=len(eligible_regret))
        result[policy]=reports
    return result


def paired_policy_results(cases,arms,choices):
    index={(r["case"],r["group"],r["layout"],r["repeat"]):r for r in arms}
    selected={(r["case"],r["policy"]):r for r in choices}
    result=[]
    for name,c in cases.items():
        x=selected[name,"M2"]
        if not x["actual"]:
            continue
        for tag in ("M0","M1","B1","B2","B3","B4","B7","B8","B9a","B9p"):
            y=selected[name,tag]
            if not y["actual"]:
                continue
            label=y["actual"]["group"]
            for j in range(c["repeats"]):
                new=index.get((name,"native",x["layout"],j))
                base=index.get((name,label,y["layout"],j))
                if not new or not base:
                    continue
                s=new["measured"]
                b=base["measured"]
                p=new["arm"]["summary"]
                q=base["arm"]["summary"]
                result.append(dict(case=name,repeat=j,baseline=tag,method_layout=x["layout"],
                    baseline_layout=y["layout"],identical_deployment=new["file"]==base["file"],
                    m2_slo=s["slo_count"],baseline_slo=b["slo_count"],offered=new["n"],
                    m2_eligible=s["attainment"]>=c["slo"]["minimum"],
                    baseline_eligible=b["attainment"]>=c["slo"]["minimum"],
                    delta_goodput=s["goodput"]-b["goodput"],
                    relative_goodput=(s["goodput"]/b["goodput"]-1) if b["goodput"] else None,
                    **{f"delta_{m}_p95":p[m]["p95"]-q[m]["p95"] for m in METRICS
                       if p.get(m) and q.get(m) and p[m]["p95"] is not None and q[m]["p95"] is not None}))
    return result


def controlled_speculation(cases,table):
    """Measure K/algorithm changes on the intersection of tested layouts."""
    same=defaultdict(list)
    scored=defaultdict(dict)
    for row in table:
        if row["group"]=="native" and row["all_registered_starts"]:
            scored[row["case"]][row["layout"]]=row
    for c in cases.values():
        key=(c["bank_sha256"],tuple(c["gpus"]),c["qps"],c["seed"],c["arrival"],
             c["workload"],tuple(sorted(c["slo"].items())))
        same[key].append(c)
    result=[]
    for group in same.values():
        for a,b in combinations(group,2):
            if (a["method"],a["k"])==(b["method"],b["k"]):
                continue
            aa,bb=scored[a["case"]],scored[b["case"]]
            shared=sorted(aa.keys()&bb.keys())
            if not shared:
                continue
            def winner(rows):
                return max((rows[l] for l in shared if rows[l]["eligible"]),
                           key=lambda r:r["goodput"],default=None)
            w1,w2=winner(aa),winner(bb)
            for name in shared:
                x,y=aa[name],bb[name]
                result.append(dict(scope="MEASURED_MATCHED_TRACE_COMMON_LAYOUTS",
                    case_a=a["case"],case_b=b["case"],method_a=a["method"],method_b=b["method"],
                    k_a=a["k"],k_b=b["k"],budget=a["budget"],qps=a["qps"],layout=name,
                    starts_a=x["starts"],starts_b=y["starts"],attainment_a=x["attainment"],
                    attainment_b=y["attainment"],goodput_a=x["goodput"],goodput_b=y["goodput"],
                    winner_a=w1["layout"] if w1 else None,winner_b=w2["layout"] if w2 else None,
                    verify_rounds_per_committed_a=x["verify_rounds_per_committed"],
                    verify_rounds_per_committed_b=y["verify_rounds_per_committed"]))
    return result


def threshold_sensitivity(arms):
    for arm in arms:
        for ttft,tpot,burst in product((500.,1000.,2000.,3000.,5000.),(10.,20.,33.,50.),(50.,100.,150.,250.)):
            s=SLO(ttft_ms=ttft,tpot_ms=tpot,burst_ms=burst)
            a=measured(arm["arm"],s)
            yield dict(case=arm["case"],group=arm["group"],layout=arm["layout"],repeat=arm["repeat"],
                       ttft_ms=ttft,tpot_ms=tpot,burst_ms=burst,e2e_fixed=True,
                       slo_count=a["slo_count"],offered=a["offered"],
                       attainment=a["attainment"],goodput=a["goodput"],
                       eligible85=a["attainment"]>=.85,eligible90=a["attainment"]>=.90,
                       eligible95=a["attainment"]>=.95,scope="OFFLINE_THRESHOLD_RESCORING")


def csv_write(path,rows):
    rows=list(rows)
    if not rows:
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sensitivity",action="store_true")
    a=p.parse_args()
    lock=read(a.lock)
    cases={r["case"]:r for r in lock["cases"]}
    lock_sha=digest(a.lock)
    arms,excluded=read_arms(a.raw,lock_sha,cases,lock["completed_epoch"])
    table=summarize_configs(arms,cases)
    choices,predictions,regions=results_for_lock(cases,table)
    paired=paired_policy_results(cases,arms,choices)
    controlled=controlled_speculation(cases,table)
    write(a.out/"evaluation.json",dict(
        lock_sha256=lock_sha,evaluation_source_sha256=digest(Path(__file__)),
        online_layout_starts=len(arms),excluded=excluded,layouts=table,choices=choices,paired=paired,
        regions=regions,predictions=predictions,prediction_metrics=metrics(predictions),
        policy_metrics=summarize_policies(choices,cases),
        controlled_speculation=controlled))
    csv_write(a.out/"online_layouts.csv",[{k:v for k,v in item.items() if k!="latency"}|
        {f"{m}_{stat}":v for m,fields in item["latency"].items() for stat,v in fields.items()}
        for item in table])
    csv_write(a.out/"selections.csv",[
        {k:v for k,v in row.items() if k!="actual"} | (
          {k:row["actual"][k] for k in ("attainment","goodput","eligible","starts","slo_counts","total_offered")}
          if row["actual"] else {}) for row in choices])
    csv_write(a.out/"paired_policy_results.csv",paired)
    csv_write(a.out/"controlled_speculation.csv",controlled)
    if a.sensitivity:
        rows=list(threshold_sensitivity(arms))
        csv_write(a.out/"slo_sensitivity.csv",rows)
        csv_write(a.out/"slo_sensitivity_one_axis.csv",[r for r in rows if
                  sum(r[key]!=limit for key,limit in
                      (("ttft_ms",5000.),("tpot_ms",33.),("burst_ms",150.)))<=1])
    recovered=sum("replacement_receipt" in r for r in excluded)
    print(f"{len(arms)} online layout starts. {recovered} interrupted layouts recovered. "
          f"{len(excluded)-recovered} missing or invalid receipts.",flush=True)


if __name__=="__main__":
    main()
