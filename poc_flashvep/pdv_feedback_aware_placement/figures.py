"""Render evidence-only plots. Missing cells and observer failures stay visible."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .interventions import v_route
from .model_validation import analyze
from .native_counters import summarize as engine_counters

def load(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def save(out,name):
    plt.tight_layout()
    plt.savefig(out/(name+".png"),dpi=150)
    plt.close()


def place(layout):
    return "".join(f"({x.upper()})" for x in layout.split(","))


def workload(out,root,rows):
    named=[("Beam 7B PRM",next((r for r in rows if "/beam_q065.json" in r["path"] and
                               r["layout"]=="p,d,v"),None)),
           ("Dynamic 7B PRM",next((r for r in rows if "m1_3g_p_d_v_1/dynamic" in r["path"]),None)),
           ("8B ORM",next((r for r in rows if r["path"].startswith("orm_overlay/")),None)),
           ("14B ThinkPRM",next((r for r in rows if r["path"].startswith("think_overlay/")),None)),
           ("34B scoring",next((r for r in rows if r["path"].startswith("cross2_llama/") and
                                 r["search"]=="beam" and r["completed"]),None))]
    named=[(k,r) for k,r in named if r and r["completed"]]
    fig,axes=plt.subplots(2,2,figsize=(11,7.4))
    for k,r in named:
        data=load(root/r["path"])
        good=[x for x in data["rows"] if x["status"]=="OK"]
        for ax,key in zip(axes[0],("input_tokens","selected_tokens"),strict=True):
            v=sorted(x[key] for x in good if key in x)
            if v:
                ax.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=k)
        freq=[len(x["verifications"]) for x in good]
        axes[1,0].scatter(r["characterization"]["v_scorings_per_generated_token"],mean(freq),label=k)
        paths=r["characterization"]["critical_path_mean_ms"]
        left=0
        for phase,c in zip(("p","d","v","host"),("#356dac","#ce883d","#9067b5","#a5a59f"),strict=True):
            value=paths.get(phase,0)/1000
            axes[1,1].barh(k,value,left=left,color=c)
            left+=value
    axes[0,0].set(xlabel="Initial prompt tokens",ylabel="Empirical CDF")
    axes[0,1].set(xlabel="Selected path tokens",ylabel="Empirical CDF")
    axes[1,0].set(xlabel="Candidate scorings per generator token",ylabel="V calls / completed request")
    for ax in (axes[0,0],axes[1,0]):
        ax.legend(fontsize=8)
    axes[1,1].set(xlabel="Mean exposed client-path time (s)",title="P, D or Agg, V, then coordinator")
    fig.suptitle("Native workload screens. Host path, not GPU service demand.")
    save(out,"01_workload_and_phase_path")


def curves(out,native):
    fig,axes=plt.subplots(3,2,figsize=(13,10.2))
    for budget,panels in zip((2,3,4),axes,strict=True):
        groups=defaultdict(list)
        for r in native:
            if r["gpu_budget"]==budget and r["search"]=="beam" and r["dataset"]=="math500_cal":
                groups[r["layout"]].append(r)
        for l,xs in sorted(groups.items()):
            xs=sorted(xs,key=lambda x:x["qps"])
            panels[0].plot([x["qps"] for x in xs],[x["final_p95_ms"]/1000 for x in xs],
                           marker="o",label=place(l))
            line,=panels[1].plot([x["qps"] for x in xs],[x["verified_gp"] for x in xs],label=place(l))
            for x in xs:
                panels[1].scatter([x["qps"]],[x["verified_gp"]],edgecolor=line.get_color(),
                                  facecolor=line.get_color() if x["decode_rate"]>=.95 else "none")
        panels[0].set(xlabel="Offered requests/s",ylabel="Final latency p95 (s)",title=f"{budget} GPU")
        panels[1].set(xlabel="Offered requests/s",ylabel="Strict verified goodput (answers/s)",
                      title=f"{budget} GPU. Open marker: Decode below 95%")
        if groups:
            panels[0].legend(fontsize=8)
    fig.suptitle("Actual Native finite cohorts. Do not infer sustained capacity.")
    save(out,"02_qps_placement")


def placement_map(out,native):
    groups=defaultdict(list)
    for r in native:
        if r["dataset"]=="math500_cal" and r["search"] in ("beam","dynamic","branching","varying"):
            groups[(r["gpu_budget"],r["search"],r["qps"])].append(r)
    cohorts=sorted({k[:2] for k in groups})
    rates=sorted({k[2] for k in groups})
    if not cohorts:
        return
    names=sorted({r["layout"] for rs in groups.values() for r in rs})
    matrix=np.full((len(cohorts),len(rates)),np.nan)
    labels={}
    for i,group in enumerate(cohorts):
        for j,rate in enumerate(rates):
            r=groups.get((*group,rate),[])
            valid=[x for x in r if x["eligible"]]
            if valid:
                best=max(valid,key=lambda x:x["verified_gp"])
                matrix[i,j]=1+names.index(best["layout"])
                labels[i,j]=place(best["layout"])
            elif r:
                matrix[i,j]=0
                labels[i,j]="None"
    fig,ax=plt.subplots(figsize=(max(7,1.48*len(rates)),.55*len(cohorts)+2.2))
    ax.imshow(matrix,aspect="auto",interpolation="nearest",cmap="Pastel1")
    for (i,j),label in labels.items():
        ax.text(j,i,label,ha="center",va="center",fontsize=8)
    ax.set(xticks=range(len(rates)),xticklabels=rates,yticks=range(len(cohorts)),
           yticklabels=[f"{g}GPU · {s}" for g,s in cohorts],xlabel="Offered requests/s",
           title="Best measured screening placement. Blank: not measured. None: no eligible arm.")
    save(out,"03_eligible_placement_map")


def replay_plot(out, rows):
    pairs=defaultdict(dict)
    for r in rows:
        if r["edges"] and r["fixed_work"] is not None:
            pairs[(r["layout"],v_route(r),r["gpus"],r["qps"])][r["edges"]]=r
    values=[(k,v) for k,v in sorted(pairs.items()) if len(v)==2 and
            v["blocking"]["fixed_work"]==v["unblocked"]["fixed_work"] and
            all(r["completed"]==r["offered"] for r in v.values())]
    if not values:
        return
    fig,(ax,az)=plt.subplots(2,1,figsize=(max(10,1.22*len(values)),6.8),sharex=True)
    x=np.arange(len(values))
    for arm,delta in (("blocking",-.17),("unblocked",.17)):
        ax.bar(x+delta,[v[arm]["final_p95_ms"]/1000 for _,v in values],.32,label=arm)
        az.bar(x+delta,[100*v[arm]["decode_rate"] for _,v in values],.32,label=arm)
    ax.set(ylabel="Final p95 (s)",title="Native fixed-work replay, not live Search or quality")
    az.set(ylabel="Decode pass (% offered)",xticks=x,
           xticklabels=[f"{place(l)}\n{route} · {gpus}\n{q} req/s" for (l,route,gpus,q),_ in values])
    ax.legend()
    save(out,"04_matched_demand")


def timeline(out,root,rows):
    selected=next((r for r in rows if r["path"]=="m1_3g_p_d_v_1/beam_q065.json.gz"),None)
    if not selected:
        return
    data=load(root/selected["path"])
    rows=[r for r in data["rows"] if r["status"]=="OK"]
    r=sorted(rows,key=lambda x:x["final_ms"])[len(rows)//2]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(11,5),sharex=True)
    origin=r["scheduled"]
    for e in r["generations"]:
        if "p_ready" in e:
            ax.broken_barh([(e["p_submit"]-origin,e["p_ready"]-e["p_submit"])],(2.3,.55),facecolor="#356dac")
        for sub in e["emissions"]:
            if "d_ready" in sub:
                ax.broken_barh([(sub["d_submit"]-origin,sub["d_ready"]-sub["d_submit"])],(1.3,.55),facecolor="#ce883d")
    for e in r["verifications"]:
        ax.broken_barh([(e["v_submit"]-origin,e["v_ready"]-e["v_submit"])],(.3,.55),facecolor="#9067b5")
    ax.set(yticks=[.55,1.55,2.55],yticklabels=["V RPC","D stream","P RPC"],
           title="Actual median request. Concurrent API spans are not kernel busy intervals.")
    for e in r["dag"]:
        if e["id"].startswith("expand"):
            bx.scatter(e["started"]-origin,e["runnable_branches"],c="#ce883d")
        if e["phase"]=="verification" and e["blocking"]:
            bx.axvspan(e["started"]-origin,e["ended"]-origin,color="#9067b5",alpha=.35)
    bx.set(xlabel="Seconds from scheduled arrival",ylabel="Runnable parents",
           title="Sampled at expansion. Violet identifies score-dependent barriers.")
    save(out,"05_feedback_timeline")


def models(out, data):
    xs,ys,zs,labels=[],[],[],[]
    for cell in data["groups"]:
        for result in cell["models"]:
            current=next(x for x in cell["candidates"] if x["layout"]==result["selected"])
            if "predicted_final_p95_ms" in result:
                k=result["selected"]
                if current["final_p95_ms"] is not None:
                    xs.append((result["model"],current["final_p95_ms"]/1000,result["predicted_final_p95_ms"][k]/1000))
                ys.append((result["model"],current["verified_gp"],result["predicted_verified_gp"][k]))
            if result["held_regret"] is not None:
                zs.append((result["model"],100*result["held_regret"]))
    if not xs:
        return
    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for values,ax,label in ((xs,axes[0],"Final p95 (s)"),(ys,axes[1],"Verified goodput")):
        maxval=max(max(x,y) for _,x,y in values)
        ax.plot([0,maxval],[0,maxval],":",color="grey")
        for mode in sorted({m for m,_,_ in values}):
            ax.scatter([x for m,x,_ in values if m==mode],[y for m,_,y in values if m==mode],label=mode)
        ax.set(xlabel=f"Measured {label}",ylabel=f"Predicted {label}")
        ax.legend(fontsize=7)
    if zs:
        groups=list(dict.fromkeys(m for m,_ in zs))
        axes[2].boxplot([[z for m,z in zs if m==mode] for mode in groups])
        axes[2].set_xticks(range(1,len(groups)+1),[g.replace("_model_selected_on_calibration","").replace("_style_partial_proxy","") for g in groups],
                           rotation=60)
        axes[2].set(ylabel="Regret (%)",title="Eligible measured candidate set")
    fig.suptitle("Predictions and held-out native measurements are different evidence.")
    save(out,"06_prediction_and_regret")


def colocation_and_scale(out,rows):
    pins=[r for r in rows if r["v_pinned"] is not None and not r["append_local"]
          and "pin_v" in r["path"] and r["final_p95_ms"] is not None]
    if pins:
        fig,axes=plt.subplots(1,3,figsize=(11,4.1))
        for ax,k in zip(axes,("ttft_p95_ms","tbt_p99_ms","final_p95_ms"),strict=True):
            for j,g in enumerate(("v","dv","pv")):
                v=[r[k] for r in pins if v_route(r)==g and r[k] is not None]
                ax.scatter([j]*len(v),v)
            ax.set(xticks=range(3),xticklabels=["V","DV","PV"],ylabel=k)
        fig.suptitle("All models stay resident. Only the active V route changes.")
        save(out,"07_resident_colocation")
    scale=[r for r in rows if r["path"].startswith(("scale6","scale8")) and r["completed"]]
    if scale:
        fig,ax=plt.subplots(figsize=(9.8,4.6))
        for l in sorted({r["layout"] for r in scale}):
            x=sorted((r for r in scale if r["layout"]==l),key=lambda r:r["qps"])
            ax.plot([r["qps"] for r in x],[r["verified_gp"]/r["gpu_budget"] for r in x],"o-",label=place(l))
        ax.set(xlabel="Offered requests/s",ylabel="Verified goodput / GPU",title="Only executed deployments")
        ax.legend(fontsize=8)
        save(out,"08_scaling_efficiency")
    warm=[r for r in rows if r["path"].startswith("scale_warm") and r["completed"]]
    if warm:
        fig,axes=plt.subplots(1,3,figsize=(15,4.8))
        for budget,ax in zip((4,6,8),axes,strict=True):
            by=defaultdict(list)
            for r in warm:
                if r["gpu_budget"]==budget:
                    by[(r["layout"],r["qps"])].append(r)
            for layout in sorted({l for l,_ in by}):
                q=sorted(x for l,x in by if l==layout)
                points=[[r["verified_gp"]/budget for r in by[(layout,x)]] for x in q]
                center=[mean(x) for x in points]
                limits=[[y-min(x) for x,y in zip(points,center,strict=True)],
                        [max(x)-y for x,y in zip(points,center,strict=True)]]
                ax.errorbar(q,center,yerr=limits,fmt="o-",label=place(layout),capsize=3)
            ax.set_title(f"{budget} GPU")
            ax.set_xlabel("Offered requests/s")
            if by:
                ax.legend(fontsize=7)
        axes[0].set_ylabel("Verified goodput / GPU")
        fig.suptitle("Expanded warm-up cohorts. Ranges span observed starts; not confidence intervals.")
        save(out,"12_warmed_placement_efficiency")


def profile(out,root):
    p=root/"v_isolate/physical.json"
    if not p.exists():
        return
    data=json.loads(p.read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for bucket,c in (("short","#356dac"),("long","#9067b5")):
        cell=[x for x in data["groups"] if x["bucket"]==bucket]
        axes[0].plot([x["batch"] for x in cell],[x["clean_http_ms"]["p50"] for x in cell],"o-",color=c,label=bucket)
        axes[1].plot([x["batch"] for x in cell],[x["kernel_union_ms"]["p50"] for x in cell],":",color=c,label=bucket)
        for x in cell:
            axes[1].scatter(x["batch"],x["kernel_union_ms"]["p50"],edgecolors=c,
                            facecolors=c if x["qualified"] else "none")
    axes[0].set(xlabel="Submitted native pooling rows",ylabel="Clean V HTTP median (ms)")
    axes[1].set(xlabel="Submitted native pooling rows",ylabel="Kernel union median (ms)",
                title="Open marker: observer check failed")
    for ax in axes:
        ax.legend()
    fig.suptitle("Isolated H100 V profiling. API rows need not equal the physical engine batch.")
    save(out,"09_verifier_batch_profile")


def pareto(out,rows):
    selected=[r for r in rows if r["completed"] and r["path"].startswith("held3_") and
              r["search"]=="beam" and r["accuracy"] is not None]
    if not selected:
        return
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for layout in sorted({r["layout"] for r in selected}):
        v=[r for r in selected if r["layout"]==layout]
        a=axes[0].scatter([r["final_p95_ms"]/1000 for r in v],[100*r["accuracy"] for r in v],
                          label=place(layout))
        axes[1].scatter([r["gpu_budget"]*r["duration_s"]/(r["offered"]*r["accuracy"]) for r in v if r["accuracy"]],
                        [r["verified_gp"] for r in v if r["accuracy"]],color=a.get_facecolor(),label=place(layout))
    axes[0].set(xlabel="Final p95 (s)",ylabel="Correct / offered (%)")
    axes[1].set(xlabel="Reserved serving GPU-s / correct answer",ylabel="Strict verified goodput")
    axes[0].legend()
    fig.suptitle("Held-out native serving. Each point is a server start.")
    save(out,"10_held_quality_latency_gpu_efficiency")


def warm_start_plot(out,root,rows):
    picked=[r for r in rows if r["qps"]==2.5 and r["completed"] and
            r["path"].startswith(("scale6/","scale_warm6/"))]
    if not picked:
        return
    fig,axes=plt.subplots(len(picked),1,figsize=(11,3.1*len(picked)),sharex=True,squeeze=False)
    for ax,r in zip(axes[:,0],picked,strict=True):
        raw_path=root/r["path"]
        raw=load(raw_path)
        receipt=raw_path.parent/"server/ready.json"
        config=json.loads(receipt.read_text())
        by_url={e["url"]:e["prompt_tokens"] for e in r["prompt_counts_before"]}
        warmed={x["index"]:by_url.get(x["url"],0)>0 for x in config["lanes"]}
        for ix,request in enumerate(raw["rows"]):
            if request["status"]!="OK":
                continue
            g=request["generations"][0]
            used=[g[k] for k in ("p_worker","d_worker") if g.get(k) is not None]
            latency=min(b["times"][0] for b in request["branches"])/1000
            ax.scatter(ix+1,latency,c="#356dac" if all(warmed[j] for j in used) else "#ce883d",s=13)
        ax.axhline(5,linestyle=":",color="grey",label="5 s TTFT SLO")
        ax.set(ylabel="Client TTFT (s)",title=f"{place(r['layout'])}. Warm inputs: {r['warm_count']}")
    axes[-1,0].set(xlabel="Arrival order in the matched cohort")
    fig.suptitle("A zero prior prompt-token count is diagnostic, not evidence of a cold GPU kernel.")
    axes[0,0].scatter([],[],c="#ce883d",label="Initial P or D had zero prior prompt tokens")
    axes[0,0].scatter([],[],c="#356dac",label="All initial generator workers had prior prompt tokens")
    axes[0,0].legend(fontsize=8)
    save(out,"11_replica_warmup_and_ttft")


def rank_ablation(out,optimizer):
    invariant={"invariant_performance","replication_4gpu_invariant"}
    slices=[(name,analyze(dict(optimizer,groups=[g for g in optimizer["groups"]
                                               if (g["evaluation_family"] in invariant)==enabled]))["models"])
            for name,enabled in (("Default native mode",False),("Batch Invariance (out of distribution)",True))]
    slices=[(label,summary) for label,summary in slices if any(m.startswith("M") for m in summary)]
    if not slices:
        return
    fig,axes=plt.subplots(len(slices),2,figsize=(11,3.6*len(slices)),squeeze=False)
    for (label,summary),(err,decisions) in zip(slices,axes,strict=True):
        names=[name for name in summary if name.startswith("M")]
        x=np.arange(len(names))
        values=[100*summary[name]["median_final_p95_ape"]
                if summary[name]["median_final_p95_ape"] is not None else np.nan for name in names]
        err.bar(x,values,color="#356dac")
        err.set(ylabel="Median cell-wise final p95 MAPE (%)",xticks=x,xticklabels=names,title=label)
        false_neg=[(summary[name]["feasibility_counts"] or {}).get("pred0_actual1",0) for name in names]
        false_pos=[(summary[name]["feasibility_counts"] or {}).get("pred1_actual0",0) for name in names]
        decisions.bar(x-.17,false_neg,width=.34,label="missed eligible arm",color="#ce883d")
        decisions.bar(x+.17,false_pos,width=.34,label="false feasible arm",color="#9067b5")
        decisions.set(ylabel="Held-out candidate count",xticks=x,xticklabels=names,title=label)
        decisions.legend()
    fig.suptitle("Prediction errors by execution mode. The model used default-mode calibration only.")
    save(out,"13_cost_model_strict_feasibility")


def resident_matrix(out,rows):
    pins=[r for r in rows if r["v_pinned"] is not None and not r["edges"]
          and not r.get("v_defer_d_active_ms") and r["completed"] and
          (Path(r["path"]).name.startswith("pin_v") or Path(r["path"]).name in
           ("dedicated.json.gz","on_d.json.gz","on_p.json.gz"))]
    if not pins:
        return
    cells=defaultdict(lambda:defaultdict(list))
    for r in pins:
        cells[r["path"].split("/")[0]][v_route(r)].append(r)
    proxies=[("P-side HTTP p95",lambda r:r["characterization"]["p_http_ms"]["p95"]),
             ("D-side delivery-gap p99",lambda r:r["tbt_p99_ms"]),
             ("V-side HTTP p95",lambda r:r["characterization"]["v_rpc_ms"]["p95"])]
    fig,axes=plt.subplots(1,len(cells),figsize=(4.5*len(cells),4.8),squeeze=False)
    for ax,(case,records) in zip(axes[0],sorted(cells.items()),strict=True):
        ratios=np.full((len(proxies),2),np.nan)
        for i,(_,value) in enumerate(proxies):
            ref=[y for r in records.get("v",[]) if (y:=value(r)) is not None]
            for j,g in enumerate(("dv","pv")):
                col=[y for r in records.get(g,[]) if (y:=value(r)) is not None]
                if ref and col and mean(ref)>0:
                    ratios[i,j]=mean(col)/mean(ref)
        ax.imshow(ratios,vmin=.7,vmax=1.7,cmap="coolwarm",aspect="auto")
        for i in range(len(proxies)):
            for j in range(2):
                val=ratios[i,j]
                ax.text(j,i,f"{val:.2f}×" if np.isfinite(val) else "Not measured",ha="center",va="center")
        ax.set(xticks=[0,1],xticklabels=["V on D","V on P"],yticks=range(len(proxies)),
               yticklabels=[k for k,_ in proxies],title=case)
    fig.suptitle("Relative to dedicated V with identical residency. Host observations, not isolated GPU costs.")
    save(out,"14_colocation_host_interference_matrix")


def domains(out,root,rows):
    selected=[("Math","m1_3g_p_d_v_1/beam_q065"),
              ("AIME","cross2_primary/gen_v/aime"),
              ("Science, ThinkPRM","cross2_think/gen_v/gpqa"),
              ("Coding, PRM","cross2_primary/gen_v/code"),
              ("Science, ORM","orm_cross_domain/gen_v/science"),
              ("Coding, ORM","orm_cross_domain/gen_v/coding")]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    series=0
    for name,prefix in selected:
        r=next((r for r in rows if r["path"].startswith(prefix) and r["completed"]),None)
        if not r:
            continue
        raw=load(root/r["path"])
        good=[x for x in raw["rows"] if x["status"]=="OK"]
        for ax,key in zip(axes,("input_tokens","selected_tokens"),strict=True):
            values=sorted(x[key] for x in good)
            ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",label=f"{name} (n={len(values)})")
        series+=1
    axes[0].set(xlabel="Initial input tokens",ylabel="Empirical CDF")
    axes[1].set(xlabel="Selected path tokens",ylabel="Empirical CDF")
    if series:
        axes[0].legend(fontsize=8)
    fig.suptitle("Actual task cohorts. Model and search budgets differ.")
    save(out,"15_task_output_and_input_distributions")


def spex_plot(out,data):
    source=data["upstream_sglang_nonstreaming"]
    native=data["native_transport_adaptation"]
    if not source and not native:
        return
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.3))
    for name,r in source.items():
        if r["final_p95_s"] is not None:
            a.scatter(r["measured_expansions"],r["final_p95_s"],label=f"{name}: {r['correct']}/{r['offered']} correct")
    a.set(xlabel="Expansions in the measured cohort",ylabel="Final p95 (s)",
          title="Public SGLang: nonstreaming")
    if source:
        a.legend(fontsize=8)
    for r in native.values():
        m=r["metrics"]
        if m["final_p95_s"] is not None:
            mode="spec + D append" if r["controls"].get("append_max_active") else (
                "spec" if r["controls"]["speculative"] else "sync")
            name=place(",".join(r["controls"]["layout"]))
            b.scatter(m["verified_goodput"],m["final_p95_s"],
                      label=f"{name} · {mode} · Decode {m['decode_pass']}/{m['offered']}")
    b.set(xlabel="Strict verified goodput (answers/s)",ylabel="Final p95 (s)",
          title="Native transport adaptation")
    handles,_=b.get_legend_handles_labels()
    if handles:
        b.legend(fontsize=8)
    fig.suptitle("Wholly separate panels. Runtime, model routing, and evaluation boundary differ.")
    save(out,"16_public_and_native_spex")


def engine_gap_plot(out,data):
    sample=data["runs"].get("held3_left/pd_pd_v_r1/beam_semantic_q25.json.gz")
    if not sample or not sample["native_gt_ms_count_bounds"]:
        return
    bounds=sample["native_gt_ms_count_bounds"]
    x=sorted(map(int,bounds))
    lo=[bounds[str(k)][0] for k in x]
    hi=[bounds[str(k)][1] for k in x]
    client=[sample["client_gaps"].get(str(k),0) for k in x]
    fig,ax=plt.subplots(figsize=(8.0,4.6))
    ax.plot(x,client,"o-",label="Client positive delivery gaps")
    ax.fill_between(x,lo,hi,alpha=.25,label="Native histogram count bounds")
    ax.scatter([k for k,a,b in zip(x,lo,hi,strict=True) if a==b],
               [a for a,b in zip(lo,hi,strict=True) if a==b],marker="+",s=60,label="Exact native bucket cut")
    ax.set(xscale="log",yscale="symlog",xlabel="Threshold (ms)",ylabel="Gaps longer than the threshold",
           title="128 requests; first Hybrid 3GPU start")
    ax.axvline(34,linestyle=":",color="grey")
    ax.legend(fontsize=8)
    fig.suptitle("Aggregate counts on separate boundaries. No one-to-one token join.")
    save(out,"17_native_and_client_gap_counts")


def generative_placement(out,rows):
    cells=defaultdict(dict)
    for r in rows:
        if r["path"].startswith("cross4_think_") and "/math_" in r["path"] and r["completed"]:
            cells[(r["search"],r["qps"])][r["layout"]]=r
    if not cells:
        return
    cases=sorted(cells)
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.8))
    for i,layout in enumerate(("pd,pd,pd,v","pd,pd,v,v")):
        data=[(j,cells[key][layout]) for j,key in enumerate(cases) if layout in cells[key]]
        locations=[j-.19+(.38*i) for j,_ in data]
        a=axes[0].bar(locations,[r["final_p95_ms"]/1000 for _,r in data],.36,label=place(layout))
        axes[1].bar(locations,[100*r["decode_rate"] for _,r in data],.36)
        b=axes[2].bar(locations,[r["verified_gp"] for _,r in data],.36)
        axes[0].bar_label(a,[f"{r['completed']}/{r['offered']}" for _,r in data],fontsize=8)
        axes[2].bar_label(b,[f"{r['verified_correct_joint']}/{r['offered']}" for _,r in data],fontsize=8)
    for ax in axes:
        ax.set(xticks=range(len(cases)),xticklabels=[f"{s.upper()}\n{q} req/s" for s,q in cases])
    axes[0].set(ylabel="Final p95 (s)",title="Labels: completed / offered")
    axes[1].set(ylabel="Decode pass (% offered)")
    axes[2].set(ylabel="Verified goodput (answers/s)",title="Labels: correct and SLO / offered")
    axes[0].axhline(60,color="grey",linestyle=":",linewidth=1)
    axes[1].axhline(95,color="grey",linestyle=":",linewidth=1)
    axes[0].legend(fontsize=8)
    fig.suptitle("Native Qwen3-8B and ThinkPRM-14B: 4-GPU screening. One start per placement.")
    save(out,"18_generative_v_placement")


def priority_plot(out,data):
    pairs=[entry for entry in data["pairs"] if entry.get("policy","feedback_priority")=="feedback_priority"]
    if not pairs:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for i,group in enumerate(("beam","bon")):
        for entry in pairs:
            before=entry["default"]["classes"][group]["final_ms"]["p95"]
            after=entry["method"]["classes"][group]["final_ms"]["p95"]
            if before is None or after is None:
                continue
            placement=Path(entry["default_path"]).parent
            axes[i].plot([0,1],[before/1000,after/1000],"o-",label=f"{placement.name} · {placement.parent.name[-5:]}")
        axes[i].set(xticks=[0,1],xticklabels=["priority 0","bounded -1"],
                    ylabel="Completed requests' final p95 (s)",title=group.upper())
    axes[0].legend(fontsize=8)
    fig.suptitle("Native V priority control with the same mixed workload. Failures are kept in the raw cohort.")
    save(out,"19_native_v_priority_control")


def verdict_priority_plot(out,data):
    pairs=[entry for entry in data["pairs"] if entry.get("policy")=="verdict_priority"]
    if not pairs:
        return
    fig,axes=plt.subplots(1,3,figsize=(12,4.1))
    for entry in pairs:
        path=Path(entry["default_path"])
        label=f"{path.parent.name.removeprefix('v_kv')} GiB · {path.parts[0].split('_')[-1]}"
        for ax,field,name in zip(axes,("v_verdict_rpc_ms","v_critique_rpc_ms","final_ms"),
                                 ("Verdict RPC p95 (s)","Critique RPC p95 (s)","Final p95 (s)"),strict=True):
            y=[entry[key][field]["p95"] for key in ("default","method")]
            if None not in y:
                ax.plot([0,1],[x/1000 for x in y],marker="o",label=label)
            ax.set(xticks=[0,1],xticklabels=["priority 0","verdict priority"],ylabel=name)
    axes[0].legend(fontsize=8)
    fig.suptitle("Same native placement and search: priority is requested only for one-token blocking verdicts")
    save(out,"29_bounded_verdict_priority")


def verifier_intensity_distribution(out,root):
    subsets=[
        ("7B scoring", "m1_3g_p_d_v_1/beam_q065.json.gz"),
        ("34B scoring", "cross2_llama/gen_v/math_beam.json.gz"),
        ("8B ORM", "orm_overlay/online.json.gz"),
        ("14B generative", "cross4_think_right/gen2_v2/math_beam_feedback.json.gz"),
    ]
    fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    for label,name in subsets:
        path=root/name
        if not path.is_file():
            continue
        rows=[r for r in load(path)["rows"] if r["status"]=="OK"]
        ratio=[]
        calls=[]
        exposed=[]
        for r in rows:
            n=sum(len(b["token_ids"]) for b in r["branches"])
            v=r["verifications"]
            if n:
                ratio.append(sum(x["num_inputs"] for x in v)/n)
            calls.append(len(v))
            exposed.append(r["feedback_wait_ms"]/1000)
        for ax,v in zip(axes,(ratio,calls,exposed),strict=True):
            if v:
                seq=sorted(v)
                ax.step(seq,np.arange(1,len(seq)+1)/len(seq),where="post",label=f"{label} (n={len(rows)})")
    for ax,label in zip(axes,("Candidate scorings / generator token","Logical V calls / request",
                              "Blocking feedback in a request (s)"),strict=True):
        ax.set(xlabel=label,ylabel="Empirical CDF")
    axes[0].legend(fontsize=8)
    fig.suptitle("Completed native requests. Model and search settings differ across curves.")
    save(out,"20_verifier_intensity_distribution")


def generative_timeline(out,root):
    path=root/"cross4_think_right/gen2_v2/math_beam_feedback.json.gz"
    if not path.is_file():
        return
    rows=sorted((r for r in load(path)["rows"] if r["status"]=="OK"),key=lambda r:r["final_ms"])
    if not rows:
        return
    request=rows[len(rows)//2]
    zero=request["scheduled"]
    fig,ax=plt.subplots(figsize=(10,3.3))
    for g in request["generations"]:
        ax.broken_barh([(g["started"]-zero,g["ended"]-g["started"])],(2.2,.5),facecolor="#ce883d")
    for v in request["verifications"]:
        ax.broken_barh([(v["v_submit"]-zero,v["v_critique_ready"]-v["v_submit"])],(1.2,.5),
                       facecolor="#9067b5")
        ax.broken_barh([(v["v_verdict_submit"]-zero,v["v_ready"]-v["v_verdict_submit"])],(.2,.5),
                       facecolor="#356dac")
        if v["blocking"]:
            ax.axvspan(v["started"]-zero,v["ended"]-zero,color="#9067b5",alpha=.11)
    ax.set(yticks=[.45,1.45,2.45],yticklabels=["One-token verdict","Verifier critique","Generator"],
           xlabel="Seconds from scheduled arrival",
           title="Median completed ThinkPRM request; actual Native RPC spans, not GPU activity")
    save(out,"21_generative_v_feedback_timeline")


def paired_crossover(out,files):
    data=[]
    for q,filename in zip((2.5,5.),files,strict=True):
        pairs=json.loads(filename.read_text())["pairs"]
        if pairs:
            data.append((q,pairs[0]))
    if not data:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric,label in zip(axes,("final_p95","strict_verified_gp"),
                               ("Final p95 ratio","Verified goodput ratio"),strict=True):
        group=[(q,r[metric]) for q,r in data if r[metric] is not None]
        if not group:
            continue
        x=[q for q,_ in group]
        y=[r["ratio"] for _,r in group]
        limits=[[r["ratio"]-r["ci95"][0] for _,r in group],
                [r["ci95"][1]-r["ratio"] for _,r in group]]
        ax.errorbar(x,y,yerr=limits,fmt="o",capsize=6)
        ax.axhline(1,color="grey",linestyle=":")
        ax.set(xticks=x,xlabel="Offered requests/s",ylabel=label)
    fig.suptitle("8 GPU: full PDV over aggregate generators + V. Paired starts, not a qualified capacity claim.")
    save(out,"22_8gpu_paired_crossover")


def jit_timeline(out,data):
    works=data["runs"]
    specs=[(layout,warm) for layout in ("hybrid","full") for warm in (2,16)]
    if not all(f"prof_jit_{layout}/warm_{warm}/beam_q25.json.gz" in works for layout,warm in specs):
        return
    fig,axes=plt.subplots(2,2,figsize=(10,5.8),sharex=True,sharey=True)
    horizon=1.
    for ax,(layout,warm) in zip(axes.flat,specs,strict=True):
        r=works[f"prof_jit_{layout}/warm_{warm}/beam_q25.json.gz"]
        for i,gap in enumerate(sorted(r["gaps"],key=lambda x:x["start_s"])):
            ax.hlines(i+1,gap["start_s"],gap["end_s"],linewidth=1,color="#356dac",alpha=.65)
            horizon=max(horizon,gap["end_s"])
        warning_seconds={e["second"] for es in r["jit_during_measurement"].values() for e in es}
        for t in sorted(warning_seconds):
            ax.axvspan(t,t+1,color="#db8c31",alpha=.22,linewidth=0,zorder=0)
        ax.set_title(f"{layout.title()} with {warm} warm requests: {r['decode_pass']}/{r['offered']} Decode")
        if not r["gaps"] and not warning_seconds:
            ax.text(.5,.49,"No >1 s gap or measured-phase warning",transform=ax.transAxes,ha="center")
    for ax in axes[-1]:
        ax.set(xlim=(0,horizon*1.02),xlabel="Seconds after scheduled trace start")
    for ax in axes[:,0]:
        ax.set_ylabel("Recorded client gap index")
    fig.suptitle("Diagnostic: gaps >1 s (blue) and native JIT log seconds (orange); not kernel spans")
    save(out,"23_jit_and_client_gap_diagnostic")


def dag_validation(out,data):
    groups=data.get("models",{})
    if not groups or not any(m["held_cells"] for m in groups.values()):
        return
    fig,ax=plt.subplots(figsize=(6.8,5.2))
    extent=[]
    for key,series in groups.items():
        complete=[c for c in series["held_cells"] if c["complete"]]
        x=[c["measured_p95_ms"]/1000 for c in complete]
        y=[c["predicted_p95_ms"]/1000 for c in complete]
        ax.scatter(x,y,label=key)
        extent.extend(x+y)
    if extent:
        bounds=(min(extent)*.8,max(extent)*1.2)
        ax.plot(bounds,bounds,":",color="grey")
        ax.set(xlim=bounds,ylim=bounds,xscale="log",yscale="log")
    ax.set(xlabel="Measured native replay p95 (s)",ylabel="Simulated p95 (s)",
           title="Held frozen work: calibration-only cost and virtual slots")
    ax.legend()
    save(out,"24_fixed_replay_simulation_error")


def verifier_memory(out,rows):
    groups=defaultdict(list)
    for r in rows:
        if not r["path"].startswith("think_memory4_"):
            continue
        v=[x["kv_cache_bytes"] for x in r["worker_runtime_limits"] if x["role"]=="v"]
        if len(v)!=1 or v[0] is None:
            continue
        groups[r["gpus"]].append((v[0]/2**30,r,engine_counters(r).get("v",{})))
    if not groups:
        return
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharex=True)
    for label,samples in groups.items():
        sorted_samples=sorted(samples,key=lambda x:x[0])
        for ax,field in zip(axes,("preemption","queue","final"),strict=True):
            y=lambda r,c:(c.get("native_preemptions") if field=="preemption" else
                         c.get("wall_histograms",{}).get("queue",{}).get("mean_ms") if field=="queue" else
                         r["final_p95_ms"]/1000 if r["final_p95_ms"] is not None else None)
            ys=[(x,m) for x,r,c in sorted_samples if (m:=y(r,c)) is not None]
            if ys:
                ax.plot(*zip(*ys),marker="o",label=f"GPUs {label}")
            ax.set(xlabel="ThinkPRM KV budget (GiB)")
    for ax,label in zip(axes,("Native preemption count","V sequence queue mean (ms)","Final p95 (s)"),strict=True):
        ax.set_ylabel(label)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Same 4-GPU placement and search. Only the verifier KV budget changes.")
    save(out,"25_generative_verifier_kv")


def isolated_generator(out,root):
    profiles=[root/f"prof_gen_isolate_{phase}/physical.json" for phase in ("p","d")]
    cold=root/"prof_gen_isolate_p_noapc/physical.json"
    if cold.is_file():
        profiles[0]=cold
    if not any(p.is_file() for p in profiles):
        return
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.8),sharey=False)
    for phase,p,ax in zip(("p","d"),profiles,axes,strict=True):
        keys=set()
        if p.is_file():
            for x in json.loads(p.read_text())["groups"]:
                if x["qualified"]:
                    name=f"batch {x['batch']}"
                    ax.scatter(x["mean_input_tokens"],x["kernel_union_ms"]["p50"],
                               marker="o" if x["batch"]==4 else "^",color="#356dac" if x["batch"]==4 else "#ce883d",
                               label=name if name not in keys else None)
                    keys.add(name)
        if not keys:
            ax.text(.5,.5,"No qualified kernel measurements",transform=ax.transAxes,ha="center")
        else:
            ax.legend()
        ax.set(title="Cold prefill + first token" if phase=="p" else "Hot prefix + 32 output tokens",
               xlabel="Mean input tokens",ylabel="Kernel interval union p50 (ms)")
    fig.suptitle("Isolated native generator microbenchmarks. No NIXL or live search.")
    save(out,"26_isolated_generator_physical")


def confirmation(out,rows,family="replication_4gpu_confirm"):
    groups=defaultdict(dict)
    for r in rows:
        if r.get("evaluation_family")==family and r["final_p95_ms"] is not None:
            groups[r["qps"],r["gpus"],r["arrival_seed"]][r["layout"].count("v")]=r
    complete=[(key,pair) for key,pair in sorted(groups.items()) if set(pair)=={1,2}]
    if not complete:
        return
    invariant=family=="replication_4gpu_invariant"
    fig,axes=plt.subplots(1,3,figsize=(15 if invariant else 12.2,4.1))
    for i,((qps,gpus,seed),pair) in enumerate(complete):
        for n,color in ((1,"#356dac"),(2,"#ce883d")):
            r=pair[n]
            for ax,y in zip(axes,(r["final_p95_ms"]/1000,r["decode_rate"]*100,r["verified_gp"]),strict=True):
                ax.scatter(i+(n-1.5)*.24,y,c=color,label=f"G{4-n}/V{n}" if i==0 else None)
    for ax,lbl in zip(axes,("Final p95 (s)","Offered Decode pass (%)","Verified goodput (answers/s)"),strict=True):
        ax.set(xticks=range(len(complete)),xticklabels=[f"{q:g} req/s\n"+(f"seed {s%1000:03d}" if invariant else f"GPUs {g}")
                                                      for (q,g,s),_ in complete],ylabel=lbl)
    axes[1].axhline(95,color="grey",linestyle=":")
    axes[0].legend()
    fig.suptitle("4-GPU confirmation, Batch Invariance ON. Each pair shares its physical GPU set and trace."
                 if invariant else "Warmed 4-GPU confirmation. One paired start per physical GPU set and rate.")
    save(out,"31_4gpu_batch_invariant_placement" if invariant else "27_warmed_4gpu_confirmation")


def think_replay_mechanism(out,rows,feedback):
    modes=("blocking","g-overlap-only","unblocked")
    groups=defaultdict(dict)
    for r in rows:
        if (r["path"].startswith("feedback_think_mechanism4_") and r["edges"] in modes
                and r["completed"]==r["offered"] and r["path"] in feedback):
            groups[(r["gpus"],str(Path(r["path"]).parent))][r["edges"]]=r
    complete=[(g,group) for (g,_),group in sorted(groups.items()) if all(m in group for m in modes)]
    if not complete:
        return
    fig,axes=plt.subplots(1,3,figsize=(12.2,4.1))
    for g,group in complete:
        vals=[feedback[group[m]["path"]] for m in modes]
        for ax,y in zip(axes,([group[m]["final_p95_ms"]/1000 for m in modes],
                              [r["within_request_g_v_overlap_s"]["p50"] for r in vals],
                              [r["within_request_v_sum_minus_union_s"]["p50"] for r in vals]),strict=True):
            ax.plot(range(len(modes)),y,marker="o",label=f"GPUs {g}")
    for ax,lbl in zip(axes,("Final p95 (s)","Median G/V RPC overlap (s)","Median V RPC sum minus union (s)"),strict=True):
        ax.set(xticks=range(len(modes)),xticklabels=["Blocking","Only G\nunblocked","Fully\nunblocked"],ylabel=lbl)
    axes[0].legend(fontsize=8)
    fig.suptitle("Native frozen ThinkPRM replay; queue-inclusive RPC spans, not GPU overlap or live search")
    save(out,"28_frozen_thinkprm_dependency_mechanism")


def think_phase_probe_plot(out,root):
    files=sorted(root.glob("prof_think_phase_*/isolated_v/phase_cost.json.gz"))
    if not files:
        return
    cases={(phase,b):i for i,(phase,b) in enumerate((p,b) for p in ("critique","verdict") for b in (1,4))}
    fig,axes=plt.subplots(1,3,figsize=(12,4.1))
    for path in files:
        d=load(path)
        label=f"GPU {d['device'][0]}"
        for i,c in enumerate(d["cases"]):
            x=cases[c["phase"],c["submitted_width"]]
            sums=c["engine"]["wall_histograms"]
            for ax,y in zip(axes,(c["ttft_ms"]["p50"],sums["prefill"]["mean_ms"],sums["decode"]["mean_ms"]),strict=True):
                if y is not None:
                    ax.scatter(x,y,label=label if i==0 else None)
    for ax,label in zip(axes,("Client first-token p50 (ms)","Native prefill mean (ms)","Native decode mean (ms)"),strict=True):
        ax.set(xticks=list(cases.values()),xticklabels=[f"{p.title()}\nwidth {b}" for p,b in cases],ylabel=label)
    axes[0].legend()
    fig.suptitle("Isolated ThinkPRM, APC off, 8 paired inputs per cell. Native sequence wall time, not GPU busy time.")
    save(out,"30_thinkprm_isolated_phase_probe")


def bi_probe_plot(out,root):
    files=sorted(root.glob("prof_bi_probe_*/*/fixed64.json.gz"))
    if not files:
        return
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.2))
    for path in files:
        d=load(path)
        invariant=d["mode"]=="invariant"
        label=f"{d['mode']} · GPU {d['device'][0]}"
        cases=d["cases"]
        x=[c["submitted_width"] for c in cases]
        for ax,y in zip(axes,([c["tpot_ms"]["p50"] for c in cases],
                              [c["positive_gaps_gt_34"]*100/c["positive_gaps"] for c in cases]),strict=True):
            ax.plot(x,y,"o-" if invariant else "o:",label=label)
    for ax,label in zip(axes,("Client TPOT p50 (ms)","Positive gaps >34 ms (%)"),strict=True):
        ax.set(xticks=[1,4,16],xlabel="Submitted width",ylabel=label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Isolated native generator: 64 fixed output tokens, APC off, no NIXL")
    save(out,"32_native_batch_invariance_single_gpu_cost")


def large_scoring_placement(out,rows,matched_kv=False):
    prefix="llama_matchedkv4_" if matched_kv else "llama_deploy4_"
    pairs=defaultdict(dict)
    for r in rows:
        if (not r["path"].startswith(prefix) or r["completed"]!=r["offered"] or
                r["final_p95_ms"] is None or r["layout"] not in ("pd,pd,pd,v","pd,pd,v,v")):
            continue
        width=4 if Path(r["path"]).name.startswith("beam_w4_") else 2
        key=(width,r["qps"],r["gpus"],r["arrival_seed"],r["trace_sha256"])
        pairs[key][r["layout"].count("v")]=r
    complete=defaultdict(list)
    for (width,qps,*_),pair in sorted(pairs.items()):
        if set(pair)=={1,2}:
            complete[width,qps].append(pair)
    if not complete:
        return
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.0))
    metrics=(lambda r:r["final_p95_ms"]/1000, lambda r:r["verified_gp"], lambda r:r["decode_rate"]*100)
    for i,(_,blocks) in enumerate(complete.items()):
        for k,pair in enumerate(blocks):
            offset=(k-(len(blocks)-1)/2)*.06
            x=[i+offset-.14,i+offset+.14]
            for ax,metric in zip(axes,metrics,strict=True):
                y=[metric(pair[n]) for n in (1,2)]
                ax.plot(x,y,color="#9e9e9e",alpha=.55,zorder=1)
                for n,c in ((1,"#356dac"),(2,"#ce883d")):
                    ax.scatter(x[n-1],y[n-1],color=c,s=19,label=f"G{4-n}/V{n}" if i==k==0 else None,zorder=2)
    for ax,label in zip(axes,("Final p95 (s)","Verified goodput (answers/s)","Offered Decode pass (%)"),strict=True):
        ax.set(xticks=range(len(complete)),xticklabels=[f"Width {w}\n{q:g} req/s" for w,q in complete],ylabel=label)
    axes[0].legend(fontsize=8)
    axes[-1].axhline(95,color="grey",linestyle=":")
    title="Llemma7B + Reward34B, 4 H100s: "
    fig.suptitle(title+("4 GiB total V KV, independent held-out" if matched_kv else "initial native placement screen"))
    save(out,"34_large_scoring_verifier_matched_kv" if matched_kv else "33_large_scoring_verifier_screen")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","runs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--optimizer",type=Path)
    p.add_argument("--spex",type=Path)
    p.add_argument("--engine-gaps",type=Path)
    p.add_argument("--priority",type=Path)
    p.add_argument("--paired-scale",type=Path,nargs=2)
    p.add_argument("--jit",type=Path)
    p.add_argument("--dag-sim",type=Path)
    p.add_argument("--feedback",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=json.loads(a.runs.read_text())
    native=[r for r in rows if r["scope"]=="MEASURED_ONLINE_SCREEN" and r["completed"] and r["edges"] is None
            and r["v_pinned"] is None and r["offered"]>=32 and r["verifier"]=="prm"
            and r["path"].startswith(("screen","m1_3g","cross2_primary"))]
    workload(a.out,a.root,rows)
    curves(a.out,native)
    placement_map(a.out,native)
    replay_plot(a.out,rows)
    timeline(a.out,a.root,rows)
    if a.optimizer:
        prediction=json.loads(a.optimizer.read_text())
        models(a.out,prediction)
        rank_ablation(a.out,prediction)
    colocation_and_scale(a.out,rows)
    profile(a.out,a.root)
    pareto(a.out,rows)
    warm_start_plot(a.out,a.root,rows)
    resident_matrix(a.out,rows)
    domains(a.out,a.root,rows)
    generative_placement(a.out,rows)
    verifier_intensity_distribution(a.out,a.root)
    generative_timeline(a.out,a.root)
    verifier_memory(a.out,rows)
    isolated_generator(a.out,a.root)
    think_phase_probe_plot(a.out,a.root)
    bi_probe_plot(a.out,a.root)
    confirmation(a.out,rows)
    confirmation(a.out,rows,"replication_4gpu_invariant")
    large_scoring_placement(a.out,rows)
    large_scoring_placement(a.out,rows,matched_kv=True)
    if a.feedback:
        think_replay_mechanism(a.out,rows,json.loads(a.feedback.read_text()))
    if a.spex:
        spex_plot(a.out,json.loads(a.spex.read_text()))
    if a.engine_gaps:
        engine_gap_plot(a.out,json.loads(a.engine_gaps.read_text()))
    if a.priority:
        priorities=json.loads(a.priority.read_text())
        priority_plot(a.out,priorities)
        verdict_priority_plot(a.out,priorities)
    if a.paired_scale:
        paired_crossover(a.out,a.paired_scale)
    if a.jit:
        jit_timeline(a.out,json.loads(a.jit.read_text()))
    if a.dag_sim:
        dag_validation(a.out,json.loads(a.dag_sim.read_text()))


if __name__=="__main__":
    main()
