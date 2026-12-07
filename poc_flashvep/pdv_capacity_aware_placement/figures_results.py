"""Comparison panels over frozen placements and exact measured source rows."""

from collections import Counter, defaultdict
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from .figures import base, COLORS, PHASE, TEMPLATES
from .placement import from_measurement


def outcomes(series,rows,evaluation,proposed):
    cells=evaluation["cells"]
    scope=cells[0]["scope"] if cells else "UNAVAILABLE"
    methods=evaluation["summary"]
    preferred=[proposed,"B6_TriInferStyle","B7_Empirical","P_EmpiricalCapacityGuard",
               "B0_Agg","B1_FixedHybrid","B2_FixedFull"]
    selected=[k for k in preferred if k in methods and methods[k]["eligible_cells"]]
    data=[]
    if selected:
        fig,(a,b)=base(2,title="Optimizer choices: restricted regret and missed eligible layouts")
        for m in selected:
            points=sorted(c["methods"][m]["regret"] for c in cells if m in c["methods"] and
                          c["methods"][m]["regret"] is not None)
            if points:
                a.step([0.,*points],[0.,*(i/len(points) for i in range(1,len(points)+1))],
                       where="post",label=m)
        names=list(selected)
        b.barh(names,[methods[n]["missed"] for n in names],color="#b25234",label="Missed eligible")
        b.barh(names,[methods[n]["unmeasured_choices"] for n in names],
               left=[methods[n]["missed"] for n in names],color="#8c9da6",label="Unmeasured choice")
        a.set(xlabel="Regret against the best measured eligible layout",ylabel="Cumulative fraction")
        a.xaxis.set_major_formatter(PercentFormatter(1))
        b.set_xlabel("Number of decision cells")
        a.legend(frameon=False,fontsize=7)
        b.legend(frameon=False,fontsize=7)
        for c in cells:
            for m in names:
                r=c["methods"].get(m)
                if r is None:
                    continue
                data.append(dict(cohort=c["cohort"],trace=c["trace_key"],pair=c["pair"],qps=c["qps"],
                                 budget=c["budget"],method=m,selected=r["choice"],oracle=r["oracle"],
                                 source=c["arms"].get(r["choice"],{}).get("path"),regret=r["regret"],
                                 eligible=r["eligible"],unmeasured=r["unmeasured_choice"],
                                 missed=r["missed_eligible"],false_feasible=r["false_feasible"]))
        series.publish("fig16_regret_cdf",fig,data,scope+" / MEASURED_ONLINE",
                       "An abstention with a measured eligible alternative is 100% regret. Cells without a "
                       "sealed decision for a method are not counted for that method. Unmeasured choices "
                       "and cells with no eligible layout are reported separately.")
    if not cells:
        return
    trades=[]
    for m,r in methods.items():
        trades.append(dict(method=m,**r))
    if trades:
        fig,(a,b)=base(2,title="Ablation: ranking and feasibility on the same candidates")
        modes=[r["method"] for r in trades if r["method"].startswith("A")]
        if modes:
            sub=[methods[m] for m in modes]
            a.bar(modes,[x["top_k_hits"]/x["top_k_denominator"] if x["top_k_denominator"] else np.nan
                         for x in sub],color="#237c85")
            a.set(ylabel="Best measured eligible in Top-k",ylim=(0.,1.02))
            xi=np.arange(len(modes))
            b.bar(xi-.18,[x["missed"] for x in sub],width=.34,label="Missed eligible cells",color="#bb6546")
            b.bar(xi+.18,[x["false_pruned_candidates"] for x in sub],width=.34,
                  label="False-pruned candidates",color="#747f96")
            b.set_xticks(xi,modes)
            a.tick_params(axis="x",labelrotation=55)
            b.tick_params(axis="x",labelrotation=55)
            b.set_ylabel("Measured decisions / candidates")
            b.legend(frameon=False,fontsize=7)
        series.publish("fig13_24_rank_and_ablation",fig,trades,scope,
                       "A0–A7 add the declared features. A8–A14 test the guard, measured floor, batch, launch shape and sustained-rate proxies.")
    pred=[]
    forecast=proposed.partition("_R")[0]
    for c in cells:
        for k,v in c["methods"].get(forecast,{}).get("prediction_checks",{}).items():
            if v:
                pred.append(dict(source=c["arms"][k]["path"],pair=c["pair"],trace=c["trace_key"],qps=c["qps"],
                                 forecast_method=forecast,observed=int(v["actual_eligible"]),
                                 prediction=int(v["classified_feasible"])))
    if pred:
        tab=np.zeros((2,2))
        for r in pred:
            tab[r["observed"],r["prediction"]]+=1
        fig,(ax,)=base(title="SLO feasibility: frozen forecast versus measured eligibility")
        ax.imshow(tab,cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(int(tab[i,j])),va="center",ha="center",
                        color="white" if tab[i,j]>.6*np.max(tab) else "#233744")
        ax.set(xlabel="Predicted",ylabel="Observed",xticks=(0,1),yticks=(0,1),
               xticklabels=("Not eligible","Eligible"),yticklabels=("Not eligible","Eligible"))
        ax.grid(False)
        series.publish("fig17_feasibility",fig,pred,scope+" / MODELED PREDICTION",
                       f"{forecast} before any replay. Counts include measured candidates. "
                       "This matrix does not give unmeasured placements a guessed label.")

    # Comparison at the most severe eligible baseline miss. The selection is
    # declared here to show a failure case, not an average improvement.
    def qualified_miss(c):
        outcome=c["methods"].get("B6_TriInferStyle",{})
        measured=outcome.get("measured")
        return (c["oracle"] and (outcome.get("regret") or 0)>0 and measured
                and measured["qualified_warm"])

    eligible=[c for c in cells if qualified_miss(c)]
    if eligible:
        c=max(eligible,key=lambda r:(r["methods"]["B6_TriInferStyle"]["regret"],r["budget"],r["qps"]))
        legends=[]; measured=[]
        fig,(a,b)=base(2,title="Largest observed phase-style regret with a warm-qualified choice")
        for m in ("B6_TriInferStyle","B7_Empirical",proposed,"Restricted best"):
            key=c["oracle"] if m=="Restricted best" else c["methods"].get(m,{}).get("choice")
            vals=c["layout_truth"].get(key)
            legends.append(m.replace("_"," "))
            measured.append(vals)
            data.append(dict(cohort=c["cohort"],source=c["arms"].get(key,{}).get("path"),
                             method=m,placement=key,offered=c["count"],qps=c["qps"],budget=c["budget"],
                             final_p95_ms=vals["p95_ms"] if vals else None,goodput=vals["goodput"] if vals else None,
                             qualified=vals["eligible"] if vals else False))
        for ax,k,scale,title in ((a,"p95_ms",1e-3,"Final p95 (s)"),(b,"goodput",1.,"Deadline goodput (requests/s)")):
            ax.barh(legends,[v[k]*scale if v and v[k] is not None else np.nan for v in measured],
                    color=["#46819a" if v and v["eligible"] else "#bf845d" for v in measured])
            ax.set_xlabel(title)
        series.publish("fig03_phase_model_case",fig,data[-4:],scope+" / MEASURED_ONLINE",
                       f"{c['pair'].upper()}, {c['budget']} GPUs, {c['qps']:.2f} offered req/s, "
                       f"N={c['count']}, deadline {c['deadline']} s. One selected placement failure. "
                       "Warm-up failures remain in the all-attempt analysis. A blank bar is not zero latency.")


def online(series,rows,evaluation,proposed):
    by_path={r["path"]:r for r in rows}
    cells=evaluation["cells"]
    if not cells:
        return
    scope=cells[0]["scope"]
    data=[]
    for c in cells:
        for key,t in c["layout_truth"].items():
            path=c["arms"][key]["path"]
            r=by_path.get(path)
            if not r:
                continue
            d=next(x for x in r["service_deadlines"] if x["deadline_s"]==c["deadline"])
            supported=c["methods"].get(proposed,{}).get("choice")==key
            data.append(dict(source=r["path"],sha256=r["sha256"],cohort=c["cohort"],
                             trace=c["trace_key"],template=from_measurement(r).template,placement=key,
                             qps=r["qps"],pair=r["pair"],budget=r["budget"],count=r["count"],
                             policy=r["algorithm"],interval=r["verify_every"],p95=t["p95_ms"],
                             eligible=t["eligible"],accurate=r["correct"],accuracy=r["accuracy"],
                             valid=r["verified"],completion_goodput=d["completion_goodput"],
                             correct_verified_goodput=d["correct_goodput"],decode_pass=t["decode_pass_rate"],
                             gpu_s_per_valid=r["budget"]*r["duration_s"]/max(1,r["verified"]) if r["verified"] else None,
                             gpu_s_per_correct=r["budget"]*r["duration_s"]/r["correct"] if r["correct"] else None,
                             v_candidates=r["per_verified_work"]["v_candidates"]["mean"],
                             optimizer_choice=supported,empirical_best=(key==c["oracle"])))
    if not data:
        return
    fig,(a,b)=base(2,title="Native outcomes at matched budgets")
    for t in TEMPLATES:
        xs=[r for r in data if r["template"]==t and r["p95"] is not None]
        if not xs:
            continue
        a.scatter([x["qps"] for x in xs],[x["completion_goodput"] for x in xs],
                  color=COLORS[t],label=TEMPLATES[t],alpha=.6,s=23)
        b.scatter([x["p95"]/1000. for x in xs],[x["accuracy"] for x in xs],color=COLORS[t],alpha=.66,s=23)
        chosen=[x for x in xs if x["optimizer_choice"]]
        a.scatter([x["qps"] for x in chosen],[x["completion_goodput"] for x in chosen],
                  facecolors="none",edgecolors="#162535",s=65)
    a.set(xlabel="Offered QPS",ylabel="Deadline completion goodput (answers/s)")
    b.set(xlabel="Final answer p95 (s)",ylabel="Accuracy over all offered requests")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,fontsize=7)
    series.publish("fig19_20_online_outcomes",fig,data,scope+" / MEASURED_ONLINE",
                   "Points show individual native starts. Hollow rings mark a frozen selection. GPU count, model and policy are in the source table.")
    fig,(a,b)=base(2,title="Scaling and service efficiency of measured verified answers")
    px=[r for r in data if r["pair"]=="m1" and r["policy"]=="beam" and r["interval"]==1 and r["count"]>=512]
    for t in TEMPLATES:
        xs=[x for x in px if x["template"]==t]
        if xs:
            a.scatter([x["budget"] for x in xs],[x["completion_goodput"]/x["budget"] for x in xs],
                      color=COLORS[t],label=TEMPLATES[t],alpha=.64)
    for pair in sorted({r["pair"] for r in data}):
        ps=[r for r in data if r["pair"]==pair and r["gpu_s_per_valid"] is not None]
        b.scatter([r["completion_goodput"] for r in ps],[r["gpu_s_per_valid"] for r in ps],
                  label=pair.upper(),alpha=.68)
    a.set(xlabel="Physical H100 budget",ylabel="Deadline goodput / physical GPU")
    b.set(xlabel="Deadline goodput (answers/s)",ylabel="Reserved GPU-seconds / verified answer",yscale="log")
    if px:
        a.legend(frameon=False,fontsize=7)
    else:
        a.text(.5,.5,"No long M1 Beam trace in this evaluation",ha="center",transform=a.transAxes)
    b.legend(frameon=False,fontsize=7)
    series.publish("fig22_25_scaling_efficiency",fig,data,scope+" / MEASURED_ONLINE",
                   "M1 sustained points have different offered load; this is not a claim of linear scaling. Cost uses physical GPUs × cohort duration.")
    matched_panels(series,cells,by_path,scope,proposed)
    scored=[r for r in data if r["pair"]=="m1" and r["budget"] in (2,3,4) and r["v_candidates"] is not None
            and r["empirical_best"]]
    if scored:
        fig,(a,)=base(title="Empirical placements by offered load and verification demand")
        for t in TEMPLATES:
            xs=[r for r in scored if r["template"]==t]
            if xs:
                a.scatter([r["qps"] for r in xs],[r["v_candidates"] for r in xs],label=TEMPLATES[t],
                          color=COLORS[t],s=[8*r["budget"] for r in xs],alpha=.68)
        a.set(xlabel="Offered QPS",ylabel="Mean candidate scorings / verified request")
        a.legend(frameon=False,fontsize=8)
        series.publish("fig14b_crossover_scatter",fig,scored,scope+" / MEASURED_ONLINE",
                       "Only measured eligible winners. No extrapolated or interpolated cell. Size represents the physical GPU budget.")
    large=[c for c in cells if c["count"]>=512 and c["oracle"]]
    if large:
        c=max(large,key=lambda x:(x["count"],x["budget"],x["qps"]))
        fig,(a,b)=base(2,title="Outstanding work and final latency inside the arrival period")
        timing=[]
        for tag,ref in c["arms"].items():
            r=by_path[ref["path"]]
            p=from_measurement(r)
            s=r["sustained"]
            xx=[f*s["observation_horizon_s"] for f in s["interior_fractions"]]
            g=s["interior_windows"]
            if not g:
                continue
            label=p.key.split(":")[0]
            a.plot(xx,[g[0]["unsettled_start"],*(w["unsettled_end"] for w in g)],"o-",
                   label=label,color=COLORS[p.template],alpha=.66)
            b.plot(xx[1:],[w["final_p95_ms"]/1000 if w["final_p95_ms"] is not None else np.nan for w in g],
                   "o-",label=label,color=COLORS[p.template],alpha=.66)
            timing.extend(dict(source=r["path"],layout=tag,window=i+1,left_seconds=l,right_seconds=rr,**w)
                          for i,(l,rr,w) in enumerate(zip(xx,xx[1:],g)))
        a.set(xlabel="Elapsed arrivals (s)",ylabel="Client-visible outstanding requests")
        b.set(xlabel="Window end (s)",ylabel="Final p95 of valid arrivals in window (s)")
        a.legend(frameon=False,fontsize=7)
        series.publish("fig21_sustained_queue",fig,timing,scope+" / MEASURED_ONLINE",
                       "Three preregistered interior windows. Outstanding includes active requests. This is not an engine queue or a GPU trace.")

    paired_source=evaluation.get("paired_warm_qualified",evaluation.get("paired",[]))
    paired=[dict(t["quality"],cohort=t["cohort"],method=t["method"],baseline=t["baseline"],
                 warm_qualified_pairs=t.get("warm_qualified_pairs"),attempted_pairs=t.get("attempted_pairs"))
            for t in paired_source if t["method"]==proposed and
            t["baseline"] in ("B0_Agg","B6_TriInferStyle","B7_Empirical") and t["quality"]["ci95"]]
    if paired:
        fig,(a,)=base(title="Paired answer quality, clustered by source problem",height=max(3.8,.21*len(paired)+2))
        for i,r in enumerate(paired):
            lo,hi=r["ci95"]
            a.errorbar(100*r["mean_delta"],i,xerr=[[100*(r["mean_delta"]-lo)],[100*(hi-r["mean_delta"])]],
                       fmt="o",ms=4,color="#346b80")
        a.axvline(-3,color="#ac6834",linestyle="--")
        a.axvline(0,color="#9aa9ad",linestyle=":")
        a.set_yticks(range(len(paired)),[r["cohort"]+" · "+r["baseline"] for r in paired],fontsize=7)
        a.set_xlabel("Paired accuracy difference (percentage points; 95% CI)")
        series.publish("fig26_quality",fig,paired,scope+" / MEASURED_ONLINE",
                       "Both arms must pass the warm-up check. Repeated load prompts are grouped by source problem. "
                       "Dashed margin is −3 percentage points. All-attempt failures remain in the placement decision summary.")
    generalization(series,data,scope)


def matched_panels(series,cells,by_path,scope,proposed):
    selected=[]
    for cohort in ("m1_final_beam_2g","m1_final_sustain_3g","m1_final_sustain_4g"):
        found=[c for c in cells if c["cohort"]==cohort]
        if found:
            selected.append(min(found,key=lambda c:c["experiment"]))
    if selected:
        fig,axes=base(len(selected),title="Matched physical-budget comparisons",height=5.7)
        rows=[]
        for ax,c in zip(axes,selected,strict=True):
            ranked=sorted(c["layout_truth"].items(),key=lambda x:(-x[1]["goodput"],x[0]))
            labels=[k.split(":")[0] for k,_ in ranked]
            ts=[v["goodput"] for _,v in ranked]
            highlight=c["methods"].get(proposed,{}).get("choice")
            colors=["#14837b" if k==highlight else "#8babbc" for k,_ in ranked]
            ax.barh(range(len(ts)),ts,color=colors)
            ax.set_yticks(range(len(ts)),labels,fontsize=8)
            ax.invert_yaxis()
            ax.set_title(f'{c["budget"]} GPUs · QPS {c["qps"]} · N{c["count"]}')
            ax.set_xlabel("Deadline completions/s")
            rows.extend(dict(source=c["arms"][k]["path"],trace=c["trace_key"],pair=c["pair"],
                             budget=c["budget"],qps=c["qps"],offered=c["count"],placement=k,
                             selected=k==highlight,**t) for k,t in ranked)
        series.publish("fig19b_matched_online",fig,rows,scope+" / MEASURED_ONLINE",
                       "The first prespecified start per represented budget. Bars share the exact workload within a panel. Teal indicates the frozen choice.")
    cells_by_budget=[c for c in cells if c["pair"]=="m1" and c["budget"] in (2,3,4)]
    if cells_by_budget:
        rows=[]
        shown=sorted({c["budget"] for c in cells_by_budget})
        fig,axes=base(len(shown),title="Measured placement map: verification intensity and offered QPS")
        for ax,b in zip(axes,shown,strict=True):
            cohorts=defaultdict(list)
            for c in cells_by_budget:
                if c["budget"]!=b:
                    continue
                ref=next(iter(c["arms"].values()))
                r=by_path.get(ref["path"])
                if not r:
                    continue
                x=r["per_verified_work"]["v_candidates"]["mean"]
                if x is not None:
                    cohorts[(c["qps"],int(x//10)*10)].append(c)
            labels_x=sorted({q for q,_ in cohorts})
            labels_y=sorted({v for _,v in cohorts})
            for (q,y),rset in cohorts.items():
                types={from_measurement(by_path[c["arms"][c["oracle"]]["path"]]).template
                       for c in rset if c["oracle"]}
                type_=next(iter(types)) if len(types)==1 else None
                selected=TEMPLATES.get(type_,"MIXED" if types else "NONE")
                ax.add_patch(Rectangle((labels_x.index(q)-.49,labels_y.index(y)-.49),.98,.98,
                                       color=COLORS.get(type_,"#90a1a9"),alpha=.82))
                ax.text(labels_x.index(q),labels_y.index(y),selected,ha="center",va="center",
                        color="white",fontsize=8)
                for c in rset:
                    path=c["arms"].get(c["oracle"],{}).get("path")
                    rows.append(dict(source=path,pair=c["pair"],budget=b,qps=q,trace=c["trace_key"],
                                     verified_candidate_bin=y,oracle=c["oracle"],cell_label=selected,
                                     measured_candidates=c["empirical_candidate_count"]))
            ax.set(title=f"{b} GPUs",xticks=range(len(labels_x)),xticklabels=labels_x,
                   yticks=range(len(labels_y)),yticklabels=[f"{y}–{y+9}" for y in labels_y],
                   xlim=(-.5,max(.5,len(labels_x)-.5)),ylim=(-.5,max(.5,len(labels_y)-.5)),
                   xlabel="Offered QPS",ylabel="Candidate scorings / verified request")
        series.publish("fig14_placement_map",fig,rows,scope+" / MEASURED_ONLINE",
                       "Empty cells were untested. NONE means no measured eligible layout. MIXED means that starts or policies in the bin selected different templates.")


def generalization(series,data,scope):
    fig,(a,b)=base(2,title="Generalization across verifier pairs and search policies")
    tag=lambda r:f'{r["pair"].upper()} · {r["policy"].upper()}/g{r["interval"]}'
    for r in data:
        if r["p95"] is not None:
            a.scatter(tag(r),r["p95"]/1000,s=15,color=COLORS[r["template"]],alpha=.62)
        if r["gpu_s_per_correct"] is not None:
            b.scatter(tag(r),r["gpu_s_per_correct"],s=15,color=COLORS[r["template"]],alpha=.62)
    for ax,u in ((a,"Final p95 (s)"),(b,"Reserved GPU-seconds per correct answer")):
        ax.set(yscale="log",ylabel=u)
        ax.tick_params(axis="x",labelrotation=60,labelsize=7)
    for t in sorted({r["template"] for r in data}):
        a.scatter([],[],color=COLORS[t],s=18,label=TEMPLATES[t])
    a.legend(frameon=False,fontsize=7)
    series.publish("fig23_verifier_generalization",fig,data,scope+" / MEASURED_ONLINE",
                   "Panels compare actual starts; pair-specific arrivals and calibration are not zero-shot generalization.")


def workload_transfer_panel(series,cells,by_path):
    cell=next((c for c in cells if c["cohort"]=="m3_final_aime26_2g" and c["agg"]),None)
    if not cell:
        return
    agg=cell["agg"]
    checks={k:cell["methods"].get(k,{}).get("prediction_checks",{}).get(agg)
            for k in ("A0","A1")}
    if not all(checks.values()):
        return
    keys=("d_tokens","v_candidates","v_input")
    models=[]
    for k,check in checks.items():
        for metric in keys:
            d=check["demand_error"][metric]
            models.append(dict(scope="MODELED VS MEASURED_ONLINE",method=k,metric=metric,
                layout=agg,source=cell["arms"][agg]["path"],sha256=cell["arms"][agg]["sha256"],
                ratio=d["predicted"]/d["observed"],**d))
    fig,(a,b)=base(2,title="Matching candidate count does not predict harder reasoning work")
    x=np.arange(len(keys))
    for i,(k,color) in enumerate((("A0","#346b80"),("A1","#258278"))):
        a.bar(x+(i-.5)*.34,[m["ratio"] for m in models if m["method"]==k],
              width=.34,label=k,color=color)
    a.axhline(1.,color="#536978",linestyle="--",lw=.8,label="Exact forecast")
    a.set(xticks=x,xticklabels=("D output\ntokens","V candidates","V input\ntokens"),
          ylabel="Forecast / measurement",ylim=(0.,1.15),title="Agg DP2 · logical work")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,fontsize=8,ncol=3,loc="upper center")
    arms=[]
    for key,outcome in sorted(cell["layout_truth"].items()):
        r=by_path[cell["arms"][key]["path"]]
        arms.append(dict(scope="MEASURED_ONLINE",layout=key,source=r["path"],sha256=r["sha256"],
            offered=r["count"],unique_problems=r["unique_problems"],deadline_s=cell["deadline"],
            final_p95_ms=outcome["p95_ms"],pass_rate=outcome["pass_rate"],eligible=outcome["eligible"]))
    b.bar(range(len(arms)),[r["pass_rate"] for r in arms],color="#627c96")
    b.axhline(.9,color="#536978",linestyle="--",lw=.8,label="90% deadline criterion")
    b.set(xticks=range(len(arms)),xticklabels=["Agg DP2" if r["layout"]==agg
          else r["layout"].split(":")[0].upper() for r in arms],
          ylim=(0.,1.04),ylabel="Verified by 60 s / offered requests",title="All measured layouts")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend(frameon=False,fontsize=8)
    r=by_path[cell["arms"][agg]["path"]]
    series.publish("fig08b_workload_transfer_failure",fig,[*models,*arms],"SEALED PREDICTION / MEASURED_ONLINE",
        f"M3 Beam4, AIME 2026, {cell['qps']:.2f} offered requests/s, N={cell['count']}; "
        f"{r['unique_problems']} distinct problems. Every placement misses the 60 s completion criterion. "
        "One independent start. Demand uses logical tokens and candidates, not GPU time.")


def schematic(series):
    fig,(ax,)=base(title="Deployment optimization: distinguish controls from the capacity-aware path",width=9.,height=3.6)
    ax.set_axis_off()
    rows=[
        (("Phase profiles","Fixed allocation / replay","Native deployment"),.64,"AS-IS: phase-based control"),
        (("Search work + rate profiles","Joint service + load horizon","Shortlist → Native replay"),.22,"TO-BE: candidate method"),
    ]
    data=[]
    for texts,y,label in rows:
        ax.text(.01,y+.16,label,transform=ax.transAxes,fontweight="semibold",fontsize=9)
        for i,tag in enumerate(texts):
            x=.01+i*.33
            block=FancyBboxPatch((x,y),.29,.12,boxstyle="round,pad=.015",facecolor="#ebf2f6",
                                 edgecolor="#96aab4",transform=ax.transAxes)
            ax.add_patch(block)
            ax.text(x+.145,y+.06,tag,va="center",ha="center",transform=ax.transAxes,fontsize=9)
            if i:
                ax.annotate("",xy=(x-.006,y+.06),xytext=(x-.038,y+.06),xycoords="axes fraction",
                            arrowprops={"arrowstyle":"->","color":"#536978"})
            data.append(dict(scope="CONCEPTUAL",lane=label,order=i+1,component=tag))
    ax.text(.02,.045,r"Demand $W_i = \lambda\,\mathbb{E}[w_i]$  ·  Queue pressure uses calibrated placement-specific effective capacity.",
            transform=ax.transAxes,fontsize=8,color="#45616f")
    series.publish("fig11_27_architecture",fig,data,"CONCEPTUAL",
                   "A service-design diagram, not a claim of capacity or speedup. Both arms execute native model code and count coordinator costs.")


def common_exposure_panel(series, rows, evaluation):
    from .denominator_audit import audit

    # Show matched representative long traces and the first 14B Beam start.
    # An exact timeout-only renewal retains the same registered cohort.
    cohort_order = ("m3_final_beam_2g", "m1_final_sustain_4g", "m1_final_beam_6g",
                    "m1_final_beam_8g")
    selected = []
    for k in cohort_order:
        matches = [c for c in evaluation["cells"] if c["slo"] == "reasoning" and
                   c["cohort"] in (k, k+"_wait_retry") and c["agg"] and
                   c["layout_truth"][c["agg"]]["goodput"] > 0 and
                   (k != "m3_final_beam_2g" or c["experiment"].endswith("_r1"))]
        if matches:
            selected.append(matches[0])
    cells = audit(dict(cells=selected), rows)
    if not cells:
        return
    fig, axes = base(len(cells), width=max(6.4,4.55*len(cells)), height=4.85,
                     title="Drain time changes the completion-rate comparison")
    table = []
    for ax, cell in zip(axes, cells, strict=True):
        keys = list(cell["arms"])
        agg = next(k for k in keys if set(k.split(":")[0].split("/")) == {"pdv"})
        keys.remove(agg)
        keys.insert(0, agg)
        reference = cell["arms"][agg]
        records = []
        for k in keys:
            a = cell["arms"][k]
            roles = Counter(k.split(":")[0].split("/"))
            name = "Agg" if k == agg else "/".join(
                (str(roles[x]) if roles[x] > 1 else "")+x.upper() for x in roles)
            records.append(dict(
                experiment=cell["experiment"], trace=cell["trace_key"], pair=cell["pair"],
                budget=cell["budget"], layout=name, key=k, deadline_s=cell["deadline_s"],
                common_followup_s=cell["common_followup_s"], **a,
                registered_vs_agg=a["original_goodput"]/reference["original_goodput"],
                common_vs_agg=a["on_time"]/reference["on_time"],
            ))
        table.extend(records)
        x = np.arange(len(records))
        ax.bar(x-.19,[a["registered_vs_agg"] for a in records],width=.37,color="#2b6687",
               label="Registered: through drain")
        ax.bar(x+.19,[a["common_vs_agg"] for a in records],width=.37,color="#cee1e8",edgecolor="#507587",
               label="Diagnostic: common horizon")
        ax.axhline(1., color="#536978", linestyle="--", lw=.8)
        ax.set(title=f'{cell["pair"].upper()} · {cell["budget"]} GPUs · N={cell["offered"]}',
               xticks=x,xticklabels=[r["layout"]+("" if r["eligible"] else "*") for r in records],
               ylabel="Completion rate / Agg")
        ax.tick_params(axis="x", labelrotation=23, labelsize=8)
    axes[0].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0.,-.22),ncol=2)
    series.publish("fig26b_completion_denominator",fig,table,"MEASURED_ONLINE / DIAGNOSTIC SENSITIVITY",
                   "The number of verified answers completed by the request deadline is the same in both rates. "
                   "The registered rate ends at final settlement. The diagnostic uses the last planned arrival "
                   "plus the deadline for all layouts. An asterisk marks a layout that did not qualify. "
                   "The rates are not capacity estimates.")


def results(series,rows,evaluation,proposed):
    outcomes(series,rows,evaluation,proposed)
    online(series,rows,evaluation,proposed)
    workload_transfer_panel(series,evaluation["cells"],{r["path"]:r for r in rows})
    common_exposure_panel(series,rows,evaluation)
    schematic(series)
