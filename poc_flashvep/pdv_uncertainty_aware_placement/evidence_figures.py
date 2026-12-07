"""Generate measured-evidence figures and a local placement review viewer."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..pdv_capacity_aware_placement.optimizer import save, sha


PALETTE = ("#146678", "#c06720", "#6b52a3", "#357850", "#545a66")
FIELDS = ("d_tokens", "v_candidates", "v_input")
LABELS = ("Generator output", "Verifier candidates", "Verifier input")
POLICIES = {
    "tri": "TriInfer-style", "emp": "Empirical uniform", "halving": "Successive Halving",
    "generic": "Matured deadline", "queue": "User backlog", "phase": "User + V backlog",
    "burst": "User + V + burst", "a1_phase": "A1 + user/V backlog", "long": "Fixed long",
    "uniform": "A1 uniform", "joint_scout": "Joint + scout",
    "incumbent_generic": "Incumbent first: general", "incumbent_phase": "Incumbent first: V",
}


def read(path):
    return json.loads(path.read_text())


def axis(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.19, zorder=0)


def artifact(root, name, fig, rows):
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(root/(name+"."+suffix), dpi=185, bbox_inches="tight")
    plt.close(fig)
    if rows:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (root/(name+".csv")).open("w", newline="") as target:
            writer=csv.DictWriter(target,fieldnames=columns,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def development(root, destination):
    panels = {
        "demand": root/"review/frozen_joint_full_scout_development.json",
        "scout": root/"review/m3_cold_scout_audit.json",
        "burst": root/"historical/burst_audit.json",
        "prefix": root/"review/historical_prefix_decisions_with_queue.json",
    }
    source = {k: sha(p) for k, p in panels.items()}
    data = {k: read(p) for k, p in panels.items()}
    labels=("D0", "D1", "D2", "D3", "D4", "+4", "+8", "+16", "+32")
    methods=("D0", "D1", "D2", "D3", "D4", *(f"D6_scout_{n}" for n in (4,8,16,32)))
    fig, ax = plt.subplots(figsize=(9.7,4.4))
    rows=[]
    for j,(k,label) in enumerate(zip(FIELDS,LABELS,strict=True)):
        ys=[data["demand"]["evaluation"][m]["metrics"][k] for m in methods]
        ax.bar(np.arange(len(methods))+(j-1)*.245, [100*y["mape"] for y in ys],
               width=.24, label=label, color=PALETTE[j], zorder=3)
        rows.extend(dict(model=m,metric=k,n_cells=y["n_cells"],mape=y["mape"],
                         worst_underestimate=y["max_underestimation"],
                         evidence="DEVELOPMENT_PREDICTION")
                    for m,y in zip(methods,ys,strict=True))
    ax.set_xticks(range(len(methods)),labels)
    axis(ax,"Joint demand and disjoint full-search scouting",
         "Mean absolute percentage error (%)","Forecast / number of full scout problems")
    ax.legend(frameon=False, ncols=3, loc="upper right")
    artifact(destination,"01_joint_demand_development",fig,rows)

    fig, axes = plt.subplots(1,3,figsize=(11,3.5))
    rows=[]
    for ax,k,label in zip(axes,FIELDS,LABELS,strict=True):
        values=[]
        for cell in data["demand"]["uncertainty"]:
            if k not in cell["uncertainty"]:
                continue
            lo,mid,hi=cell["uncertainty"][k]
            actual=cell["actual"][k]
            w=cell["workload"]
            name=f"{w['pair'].upper()} B{w['width']}/I{w['interval']}"
            values.append((name,lo/actual,mid/actual,hi/actual))
            rows.append(dict(cell=name,target=k,actual=actual,lower=lo,center=mid,upper=hi,
                             covered=lo<=actual<=hi,evidence="EMPIRICAL_DEVELOPMENT_INTERVAL"))
        if values:
            rowsx=np.arange(len(values))
            for i,(_,lo,center,hi) in enumerate(values):
                ax.hlines(i,lo,hi,color=PALETTE[0],lw=2)
                ax.scatter(center,i,color=PALETTE[0],s=21)
            ax.axvline(1,color="#3a4149",ls="--",lw=1)
            ax.set_yticks(rowsx,[r[0] for r in values])
        axis(ax,label,xlabel="Forecast / measured mean")
    fig.suptitle("Empirical 10–90% demand intervals; no coverage guarantee",fontsize=12)
    artifact(destination,"02_demand_interval_coverage",fig,rows)

    rows=[]
    fig,ax=plt.subplots(figsize=(7.6,4.1))
    baseline=data["scout"]["no_scout"]["D4"]
    for k in FIELDS:
        observed=data["scout"]["pinned_truth"][k]
        rows.append(dict(name="No scout",metric=k,n=0,cold_equivalent_gpu_s=0.,warm_gpu_s=0.,
                         relative_error=baseline[k]/observed-1.,evidence="DEVELOPMENT_PREDICTION"))
    for row in data["scout"]["scout_cost_outcome"]:
        name=("Early" if row["scout_round_limit"] else "Full")+f" N{row['n']}"
        for k,error in row["signed_relative_error"].items():
            rows.append(dict(name=name,n=row["n"],metric=k,
                             cold_equivalent_gpu_s=row["cold_equivalent_gpu_s"],
                             warm_gpu_s=row["warm_resident_gpu_s"],relative_error=error,
                             evidence="MEASURED_NATIVE_SCOUT_WITH_DEVELOPMENT_TARGET"))
    for j,(k,label) in enumerate(zip(FIELDS,LABELS,strict=True)):
        rr=[r for r in rows if r["metric"]==k]
        ax.scatter([r["cold_equivalent_gpu_s"] for r in rr],[100*r["relative_error"] for r in rr],
                   color=PALETTE[j], label=label, s=47, zorder=3)
        if j==0:
            for i,r in enumerate(rr):
                ax.annotate(r["name"],(r["cold_equivalent_gpu_s"],100*r["relative_error"]),
                            xytext=((6,-10) if i!=3 else (6,7)),textcoords="offset points",fontsize=8)
    ax.margins(x=.095,y=.13)
    ax.axhline(0,color="#4f5258",lw=1)
    axis(ax,"Cold-equivalent scouting cost on one M3 development workload",
         "Signed demand error (%)","GPU-seconds including shared start, warm-up and stop")
    ax.legend(frameon=False)
    artifact(destination,"03_scout_cost_error",fig,rows)

    rows=[]
    fig, ax=plt.subplots(figsize=(7.2,4.))
    for i,(rate,group) in enumerate(sorted(data["burst"]["groups"].items(), key=lambda x:int(x[0]))):
        for j,mode in enumerate(("even","burst")):
            rr=[r for r in group["trials"] if r["mode"]==mode]
            x=i+(j-.5)*.32
            ax.bar(x,mean(r["p95_ms"] for r in rr),width=.29,color=PALETTE[j],alpha=.76,zorder=2,
                   label=("Even" if j==0 else "0.5 s bursts") if i==0 else None)
            ax.scatter([x-.032,x+.032],[r["p95_ms"] for r in rr],s=24,color="#172235",zorder=4)
            rows.extend(dict(rate_candidates_s=int(rate),trial=r["trial"],mode=mode,
                             group_p95_ms=r["p95_ms"],offered=r["offered"],verified=r["valid"],
                             input_tokens=r["input_tokens"],actual_submission_span_s=r["dispatch_span_s"],
                             evidence="HISTORICAL_FIXED_NATIVE_REPLAY") for r in rr)
    ax.set_xticks(range(len(data["burst"]["groups"])),sorted(data["burst"]["groups"],key=int))
    axis(ax,"Equal candidate load, different verifier tail","Group RPC p95 (ms)","Planned candidates per second")
    ax.legend(frameon=False,loc="upper left")
    artifact(destination,"04_fixed_replay_verifier_burst",fig,rows)

    fig,ax=plt.subplots(figsize=(7.9,3.8))
    keys=("generic","queue","verifier","burst")
    rows=[dict(policy=POLICIES.get(k, "User + V backlog"),**data["prefix"]["summaries"][k],
               evidence="OFFLINE_PREFIX_RULE_RECONSTRUCTION") for k in keys]
    labels=("Matured deadline","User backlog","User + V backlog","+ burst")
    wins=[r["by_reason"]["MATURED_DEADLINE_SUCCESS"]-r["early_success_but_long_fails"] for r in rows]
    errs=[r["early_success_but_long_fails"] for r in rows]
    ax.bar(range(len(rows)),wins,color=PALETTE[0],label="Long deadline passed")
    ax.bar(range(len(rows)),errs,bottom=wins,color=PALETTE[1],label="Long deadline failed")
    ax.set_xticks(range(len(rows)),labels)
    for i,(w,e) in enumerate(zip(wins,errs,strict=True)):
        ax.text(i,w+e+.4,str(e)+" false",ha="center",fontsize=9)
    ax.set_ylim(0,max(wins[i]+errs[i] for i in range(len(rows)))*1.26)
    axis(ax,"Retrospective early-success calls across 184 long traces","Count of early-success calls")
    ax.legend(frameon=False,loc="upper right")
    artifact(destination,"05_historical_prefix_false_success",fig,
             [{**{k:v for k,v in row.items() if k!="by_reason"}, "early_success":row["by_reason"]["MATURED_DEADLINE_SUCCESS"]} for row in rows])
    return source


def groups(root, studies, heldout):
    index=defaultdict(list)
    for s in heldout:
        for cell in s["cells"]:
            data=cell["dataset"].split("_")[1]
            key=(cell["pair"],cell["qps"],tuple(cell["gpus"]),cell["arrivals"],
                 data,cell["algorithm"],cell["width"],cell["interval"],cell["bon_fraction"])
            index[key].append(cell)
    for path in studies:
        s=read(path)
        spec=s["design"]
        frame=read(Path(s["forecast"]))
        primary=frame["candidate_comparisons"].get("D6") or frame["candidate_comparisons"]["D4"]
        keys=frame["original"]["compatible"]
        forecast=[{k:r.get(k) for k in ("key","estimate_available","feasible","p95_ms","goodput",
                    "effective_capacity_req_s","scenario_feasible_fraction",
                    "scenario_capacity_below_offer_fraction","predicted_bottleneck",
                    "overload")} | dict(assignment=keys.get(r["key"],{}).get("assignment"))
                    for r in primary["predictions"]]
        runs={}
        for tag,item in s["profiles"].items():
            lease=root/"leases"/(item["job"]+".json")
            record=root/item["job"]/"choice.json"
            if not lease.is_file():
                runs[tag]=dict(state="NOT_MEASURED",key=item["job"])
                continue
            receipt=read(lease)
            cap=read(Path(item["plan"]))
            elapsed=(receipt["experiment_ended_epoch"]-receipt["started_epoch"]
                     if receipt["started_epoch"] else 0.)
            raw=read(record) if record.is_file() else {}
            attempts=[]
            for a in raw.get("attempts",[]):
                r=a["result"]
                attempts.append(dict(candidate=a["key"],mode=a["mode"],rung=a["rung"],
                    count=r.get("count"),cost=a["charge_gpu_s"],qualified=r.get("qualified"),
                    deadline_rate=r.get("deadline_rate"),p95_ms=r.get("p95_ms"),
                    status=r["status"],checkpoints=r.get("all_observations",[]),
                    reason=r.get("reason"),source=r.get("path"),hard_timeout=a.get("hard_timeout",False)))
            runs[tag]=dict(state=raw.get("status",receipt["status"]),key=item["job"],
                reserved_gpu_s=elapsed*len(item["physical"]),scout_gpu_s=cap["scout_cost_gpu_s"],
                cap_gpu_s=cap["budget_gpu_s"],chosen=raw.get("picked"),attempts=attempts,
                lease_sha256=sha(lease),choice_sha256=sha(record) if raw else None,
                rank=item["rank"],scope="MEASURED_NATIVE_PROFILING" if raw else receipt["status"])
        batch=(spec["pair"],spec["qps"],tuple(map(int,spec["gpus"].split(","))),spec.get("arrival","constant"),
               spec["data"],frame["workload"]["algorithm"],frame["workload"]["width"],
               frame["workload"]["interval"],frame["workload"]["bon_share"])
        yield dict(tag=path.name.removesuffix(".study.json"),design=spec,roles=list(spec["layouts"]),
                   study_sha256=sha(path),forecast_sha256=sha(Path(s["forecast"])),
                   demand=primary["point_demand"],uncertainty=primary["empirical_bands"],
                   forecast=forecast,profiles=runs,pruned=frame["original"]["structurally_pruned"],
                   heldout=index.get(batch,[]))


def profiles(destination, portfolio):
    rows=[]
    for p in portfolio:
        for k,s in p["profiles"].items():
            if "reserved_gpu_s" not in s:
                continue
            rows.append(dict(study=p["tag"],model=p["design"]["pair"],policy=k,
                state=s["state"],chosen=s["chosen"],cap_gpu_s=s["cap_gpu_s"],
                reserved_gpu_s=s["reserved_gpu_s"],scout_gpu_s=s["scout_gpu_s"],
                attempts=len(s["attempts"]),evidence=s["scope"]))
    if not rows:
        return
    fig,ax=plt.subplots(figsize=(8.4,max(3.5,.30*len(rows)+1.7)))
    x=np.arange(len(rows))
    observed=[r["reserved_gpu_s"] for r in rows]
    scouts=[r["scout_gpu_s"] for r in rows]
    ax.barh(x,observed,color=PALETTE[0],label="Measured replay reservation")
    ax.barh(x,scouts,left=observed,color=PALETTE[1],label="Charged scout")
    ax.scatter([r["cap_gpu_s"] for r in rows],x,color="#172235",marker="|",s=120,label="Registered cap")
    ax.set_yticks(x,[f"{r['study']}: {POLICIES.get(r['policy'],r['policy'])}" for r in rows], fontsize=8)
    ax.invert_yaxis()
    axis(ax,"Measured profiling budget allocation",xlabel="Physical GPU-seconds")
    ax.legend(frameon=False,loc="lower right")
    artifact(destination,"06_measured_profile_budget",fig,rows)


def sustained_development(root, destination):
    name="m1_dev_pdvu_4gbeam_p1_after_motivation1"
    receipt=root/"leases"/(name+".json")
    if not receipt.is_file() or read(receipt)["status"]!="COLLECTED":
        return {}
    import gzip
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10.1,3.8))
    sources={}
    labels={"agg4":"Agg DP4","full":"Full 1P/2D/1V","h2v2":"2PD/2V","h3v1":"3PD/1V"}
    for i,p in enumerate(sorted((root/name).glob("*/measured.json.gz"))):
        digest=sha(p)
        sources[str(p)]=digest
        with gzip.open(p,"rt") as f:
            raw=json.load(f)
        cohort=[c for c in raw["profile_receipt"]["checkpoints"] if c["matured"]]
        out=[dict(layout=p.parent.name,qps=raw["settings"]["qps"],submitted=c["rung"],cut_s=c["cut_s"],
                  matured=c["matured"],on_time=c["on_time_matured"],
                  deadline_pass=c["on_time_matured"]/c["matured"],
                  user_rpc_outstanding=c["outstanding"],d_rpc_outstanding=c["d_outstanding"],
                  v_rpc_outstanding=c["v_outstanding"],raw_sha256=digest,
                  evidence="MEASURED_NATIVE_DEVELOPMENT_CONTINUATION") for c in cohort]
        rows.extend(out)
        for ax,k,scale in zip(axes,("deadline_pass","v_rpc_outstanding"),(100,1),strict=True):
            ax.plot([x["submitted"] for x in out],[x[k]*scale for x in out],
                    label=labels.get(p.parent.name,p.parent.name), color=PALETTE[i], marker="o")
    for ax in axes:
        ax.set_xticks(sorted({r["submitted"] for r in rows}))
    axes[0].axhline(90,color="#515760",lw=1,ls="--")
    axis(axes[0],"Matured request deadline rate","Finished within 30 s (%)","Requests already submitted")
    axis(axes[1],"Verification work awaiting completion","Outstanding V RPCs (host)","Requests already submitted")
    axes[1].legend(frameon=False,ncols=2)
    fig.suptitle("Same execution continued at 4.65 requests/s on 4 GPUs — development",fontsize=11)
    artifact(destination,"09_sustained_development_queue",fig,rows)
    return sources


def oracle_decomposition(root, destination):
    sources={}
    full=[]
    fig,axes=plt.subplots(1,2,figsize=(11.2,3.8),sharey=True)
    names=("A0","A1","O1","O2","O3","O4","O2_O3_O4","O5")
    labels=("A0","A1","O1","O2","O3","O4","O2+3+4","O5")
    for ax,tag in zip(axes,("core","broad"),strict=True):
        p=root/"historical"/f"{tag}_oracles.json"
        sources[str(p)]=sha(p)
        data=read(p)["results"]["2"]["summary"]
        observed=[data[k] for k in names]
        ax.bar(range(len(names)),[100*r["regret_p95"] for r in observed],
               color=[PALETTE[0] if k.startswith("A") else PALETTE[2] for k in names],zorder=3)
        n=observed[0]["eligible"]
        ax.set_xticks(range(len(names)),labels,rotation=25)
        ax.set_ylim(0,106)
        axis(ax,f"{tag.capitalize()}: {n} eligible archived starts", ylabel="p95 regret (%)")
        full.extend(dict(table=tag,model=k,regret_p95=r["regret_p95"],regret_median=r["regret_median"],
                         regret_worst=r["regret_worst"],eligible=r["eligible"],missed=r["missed"],
                         scope="OFFLINE_ORACLE_OR_ARCHIVED_BASELINE") for k,r in zip(names,observed,strict=True))
    fig.suptitle("Archived oracle decomposition — not deployable prediction",fontsize=11)
    artifact(destination,"10_offline_oracle_decomposition",fig,full)
    return sources


def native(destination, data):
    all_cells = [c for s in data for c in s["cells"] if not c["missing_layouts"]]
    if not all_cells:
        return
    objective="eligible_goodput"
    rows=[]
    names=("B1_FixedHybrid","profile_tri","profile_emp","profile_halving","profile_generic","profile_queue",
           "profile_long","pred_D4","profile_phase","profile_burst","profile_joint_scout",
           "profile_incumbent_generic","profile_incumbent_phase")
    fig,ax=plt.subplots(figsize=(8.1,4.4))
    for n, name in enumerate(names):
        sample=[c["results"][objective]["methods"][name] for c in all_cells if name in c["choices"]]
        values=sorted(r["regret"] for r in sample if r["regret"] is not None)
        rows.extend(dict(policy=name,cell=c["experiment"],restricted_best=c["results"][objective]["restricted_best"],
                         regret=c["results"][objective]["methods"][name]["regret"],
                         evidence="MEASURED_NATIVE_HELD_OUT")
                    for c in all_cells if name in c["choices"])
        if values:
            ax.step([0,*[100*v for v in values]],[0,*np.arange(1,len(values)+1)/len(values)],where="post",
                    color=PALETTE[n%len(PALETTE)],ls="-" if n<5 else "--",lw=1.55,
                    label=f"{POLICIES.get(name.removeprefix('profile_'),name)} (n={len(values)})")
    ax.set_xlim(-1,101)
    axis(ax,"Restricted best in new locked Native runs","Empirical cumulative fraction","Placement regret (%)")
    if ax.has_data():
        ax.legend(frameon=False,fontsize=8,ncols=2,loc="lower right")
    artifact(destination,"07_heldout_regret",fig,rows)

    selected=all_cells[0]
    values=list(selected["metrics"].values())
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.8))
    for a,key,label,scale in zip(axes,("p95_ms","goodput"),("Final p95 (s)","Deadline completions/s"),(1000,1),strict=True):
        ys=[v[key]/scale if v[key] is not None else np.nan for v in values]
        a.bar(range(len(ys)),ys,color=[PALETTE[0] if v["eligible"] else "#a6afb4" for v in values],zorder=3)
        a.set_xticks(range(len(values)),[v["key"] for v in values],rotation=25)
        axis(a,label,label)
    rows.extend(dict(experiment=selected["experiment"],candidate=v["key"],deadline_s=selected["deadline"],
                     eligible=v["eligible"],p95_ms=v["p95_ms"],common_goodput=v["goodput"],
                     registered_goodput=v["goodput_registered"],accuracy=v["accuracy"],
                     decode_pass_rate=v["decode_pass_rate"],evidence="MEASURED_NATIVE_HELD_OUT")
                for v in values)
    fig.suptitle(f"First locked complete cohort: {selected['pair'].upper()}, QPS {selected['qps']}, "
                 f"{len(selected['gpus'])} GPUs, n={selected['count']}. Gray = ineligible.",fontsize=10)
    artifact(destination,"08_native_placement_first_cohort",fig,rows)


def render(root, out, studies, heldout):
    out.mkdir(parents=True,exist_ok=True)
    sources=development(root,out)
    sources.update(sustained_development(root,out))
    sources.update(oracle_decomposition(root,out))
    locks=[read(path) for path in heldout]
    if any(v["scope"]!="MEASURED_NATIVE_HELD_OUT" for v in locks):
        raise ValueError("Native figures require locked held-out reports.")
    portfolio=list(groups(root,studies,locks))
    profiles(out,portfolio)
    native(out,locks)
    payload=dict(studies=portfolio, sources={**sources,**{str(p):sha(p) for p in [*studies,*heldout]}},
                 scope="DEVELOPMENT_AND_LOCKED_NATIVE_EVIDENCE")
    template=Path(__file__).with_name("viewer_template.html").read_text()
    content=json.dumps(payload,separators=(",",":"),ensure_ascii=True,allow_nan=False).replace("<",r"\u003c")
    (out/"pdv_adaptive_placement_interactive.html").write_text(template.replace("__EVIDENCE__",content))
    save(out/"figure_reproduction.json",dict(sources=payload["sources"],generator_sha256=sha(Path(__file__)),
        template_sha256=sha(Path(__file__).with_name("viewer_template.html")),
        output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and
                       p.name!="figure_reproduction.json"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--study",type=Path,action="append",required=True)
    p.add_argument("--heldout",type=Path,action="append",default=[])
    a=p.parse_args()
    render(a.root,a.out,a.study,a.heldout)


if __name__=="__main__":
    main()
