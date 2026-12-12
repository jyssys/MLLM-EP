"""Draw measured and predicted Phase VII results without filling missing cells."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import read


P,D,V="#6489D0","#299C83","#D99A3B"
GRAY,RED="#9A9DA6","#C0504D"
MODELS={"M0":GRAY,"M1":P,"M2":D}
FAMILY={"Agg":GRAY,"P/DV":P,"PV/D":D,"PD/V":V}
MATCHED="QUALIFIED_MATCHED_PHYSICAL_EDGES"


def save(fig,out,name,caption):
    fig.savefig(out/(name+".png"),dpi=210,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    with (out/(name+".caption.txt")).open("x") as f:
        f.write(caption+"\n")
    plt.close(fig)


def message(ax,line):
    ax.text(.5,.5,line,transform=ax.transAxes,ha="center",va="center",color="#555561",wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def flow(ax,items,colors):
    n=len(items)
    for i,(text,color) in enumerate(zip(items,colors,strict=True)):
        x=(i+.5)/n
        ax.text(x,.58,text,ha="center",va="center",fontsize=9,
                bbox=dict(boxstyle="round,pad=.45",ec=color,fc="white",lw=1.5),
                transform=ax.transAxes)
        if i<n-1:
            ax.annotate("",xy=((i+1.5)/n-.075,.58),xytext=(x+.075,.58),xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->",color="#515460",lw=1.25))
    ax.axis("off")


def track_a(a,out):
    fig,ax=plt.subplots(figsize=(11,2.1))
    flow(ax,["A1  Raw transfer\nDevice service","A2  Narrow messages\nHost boundary",
             "A3  Extra coordination\nAfter common work","A4  Observed wait\nMay include compute"],
         [P,D,V,GRAY])
    ax.set_title("Narrow and broad D/V communication accounting")
    save(fig,out,"01_communication_accounting",
         "These definitions describe distinct measurement scopes. They are not additive components.")

    p=a["physical"]
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    best=max((x for x in p if x["evidence"]==MATCHED and x["matched_cycles"]),
             key=lambda x:x["matched_cycles"],default=None)
    for ax,dir,title in zip(axs,["v_to_d","d_to_v"],["Verify end to Draft start","Draft end to Verify start"]):
        if not best:
            message(ax,"No qualified matched physical edges")
        else:
            arms=["local","remote"]
            key=lambda a,s:best[f"{a}_{dir}_{s}_ms"]
            gap=np.asarray([key(k,"gap")["mean"] for k in arms])
            common=np.asarray([key(k,"common_gpu")["mean"] for k in arms])
            extra=np.asarray([key(k,"extra_remote")["mean"] for k in arms])
            tail=[key(k,"gap")["p95"] for k in arms]
            ticks=["Native P/DV","Graph PV/D"]
            ax.bar(ticks,common,color=P,width=.52,label="Observed common GPU work")
            ax.bar(ticks,extra,bottom=common,color=V,width=.52,label="Identified remote-only work")
            ax.bar(ticks,np.maximum(0.,gap-common-extra),bottom=common+extra,
                   color=GRAY,width=.52,label="Unclassified gap")
            ax.scatter(np.arange(2)+.21,tail,marker="_",s=145,color="#202433",label="Total gap p95")
            for i,y in enumerate(gap):
                ax.text(i,y,f"{y:.2f}",ha="center",va="bottom",fontsize=8)
            ax.set_ylabel("Physical edge gap (ms)")
            ax.legend(frameon=False,fontsize=7)
        ax.set_title(title)
    fig.suptitle("Matched physical boundaries: local versus remote")
    detail="" if not best else f" The displayed condition is {name(best)}, with {best['matched_cycles']} matched cycles."
    save(fig,out,"02_matched_physical_boundaries",
         "Stacked bars show means over the same matched cycles. The total-gap p95 markers are not confidence intervals. "
         "The unclassified segment can contain ordinary local work as well as extra remote delay."+detail)

    narrow=a["narrow_prior"]
    fig,axs=plt.subplots(2,2,figsize=(11,7.7),layout="constrained")
    for ax,length in zip(axs.ravel(),("i1k","i4k","i16k","i32k"),strict=True):
        valid=[r for r in narrow if r["method"]=="dflash" and r["k"]==15
               and r["workload"].startswith(length+"_")]
        for key,lab,c,style in (("kv_ms","Phase VI initial KV",P,"o"),
                                  ("protocol_ms","Phase VI narrow messages",D,"s"),
                                  ("target_blocking_copy_or_prior_gpu_ms","Phase VI observed A4",GRAY,"x")):
            values=sorted((r["pv_output"]["p50"],r[key]["p50"])
                          for r in valid if r.get(key) and r.get("pv_output"))
            if values:
                ax.scatter(*zip(*values),marker=style,color=c,label=lab,alpha=.28,s=28)
        for level,marker in ((MATCHED,"D"),("DIAGNOSTIC_PHYSICAL_EDGES","x")):
            current=[r for r in p if r["method"]=="dflash" and r["k"]==15
                     and r["workload"].startswith(length+"_") and r["evidence"]==level and r["output"]
                     and r.get("remote_only_identified_ms")]
            if level==MATCHED:
                series=(("kv_exposed_ms","Initial exposed KV",P,"o"),
                        ("narrow_messages_ms","Narrow messages",D,"s"),
                        ("remote_only_identified_ms","Identified A3 subset",V,marker),
                        ("observed_blocking_ms","Observed boundary (A4)","#555561","^"))
            else:
                series=(("remote_only_identified_ms","A3 subset (diagnostic)",V,marker),)
            for key,lab,color,symbol in series:
                points=[(r["output"]["p50"],r[key]["p50"]) for r in current if r.get(key)
                        and r[key]["p50"]>0]
                if points:
                    ax.scatter(*zip(*points),s=48,color=color,marker=symbol,label=lab,zorder=3)
        unmatched=[r for r in p if r["method"]=="dflash" and r["k"]==15
                   and r["workload"].startswith(length+"_")
                   and r.get("request_only_count",0)
                   and r.get("request_only_evidence")=="QUALIFIED_PROFILES_UNMATCHED_BATCH"]
        # Show a length cell with no matched shape as descriptive only.
        if unmatched and not any(r["evidence"]==MATCHED and r["workload"].startswith(length+"_")
                                 for r in p):
            for key,color,lab in (("kv_exposed_ms",P,"Initial KV (shape unmatched)"),
                                  ("remote_only_identified_ms",V,"A3 subset (shape unmatched)")):
                points=[(r["request_only_output"]["p50"],r["request_only_"+key]["p50"])
                        for r in unmatched if r.get("request_only_"+key)
                        and r["request_only_"+key]["p50"]>0]
                if points:
                    ax.scatter(*zip(*points),s=62,edgecolor=color,facecolor="none",
                               marker="^",label=lab,zorder=4)
        ax.set_title(length[1:].upper()+" input tokens")
        ax.set_xlabel("Committed output tokens")
        ax.set_ylabel("Cumulative latency per request (ms)")
        if ax.collections:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend(frameon=False,fontsize=7)
        else:
            message(ax,"No paired observations")
    fig.suptitle("Initial KV handoff and recurrent D/V coordination — DFlash K15")
    save(fig,out,"03_communication_crossover",
         "Solid points show matched in-window requests. Faint points are Phase VI host evidence, not a matched control. "
         "Diamonds cover identified remote physical edges. The full A4 boundary is not additional communication. "
         "Open triangles use qualified profiles without a common batch shape. "
         "No points or line segments fill unmeasured broad coordination.")

    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    keep=[r for r in p if r.get("remote_only_identified_generation_share")]
    if keep:
        x=np.arange(len(keep))
        first=[100*r["remote_only_identified_generation_share"]["p50"] for r in keep]
        second=[100*r["remote_only_identified_share_of_e2e"]["p50"] for r in keep]
        for i,r in enumerate(keep):
            h=None if r["evidence"]==MATCHED else "//"
            ax.bar(i-.18,first[i],.36,color=D,hatch=h)
            ax.bar(i+.18,second[i],.36,color=P,hatch=h)
        ax.scatter([],[],color=D,marker="s",label="Generation")
        ax.scatter([],[],color=P,marker="s",label="End to end")
        ax.axhline(15,color=GRAY,ls=":",label="15% reference")
        ax.set_xticks(x,[name(r) for r in keep],rotation=28,ha="right",fontsize=8)
        ax.legend(frameon=False)
        ax.set_ylabel("Identified share (%)")
    else:
        message(ax,"No joined request breakdown")
    ax.set_title("Identified remote coordination share")
    save(fig,out,"04_communication_share",
         "Fractions compare identified remote edge time with the whole request. Hatched bars are diagnostic. "
         "These fractions do not bound unmeasured coordination from above.")


def name(r):
    method={"dflash":"DFlash","eagle3":"EAGLE3"}.get(r["method"],r["method"])
    source=Path(r.get("file","")).stem
    repeat=" · repeat" if "repeat" in source else ""
    if "unmarked" in source:
        repeat+=" (no DMA marks)"
    return f"{method} K{r['k']} {r['workload']} · {r['qps']:g} QPS"+repeat


def label(s):
    return s.removeprefix("g").replace("_dflash_","G DFlash ").replace("_eagle_","G EAGLE3 ").replace("_"," ")


def track_b(pred,locked,validate,physical,out,sensitivity):
    fig,ax=plt.subplots(figsize=(12.4,2.3))
    flow(ax,["History and\nphysical anchors","Predict output\nand acceptance","Predict joint\nlatency outcomes",
             "Select topology\nunder SLOs","Freeze and launch\nNative vLLM"],[P,D,V,P,D])
    ax.set_title("Static SD-aware deployment optimizer")
    save(fig,out,"05_deployment_optimizer",
         "The decision uses only historical outcomes and declared inputs. Online scoring follows the sealed decision.")

    fig,axs=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    for a,meth in zip(axs,("eagle3","dflash"),strict=True):
        candidates=[r for r in physical if r["method"]==meth]
        run=lambda r:Path(r["source"]).parents[1].name
        cell=[r for r in candidates if run(r).startswith("physicalk_")
              and (meth!="dflash" or run(r).endswith("_short"))]
        kk=sorted({r["k"] for r in cell})
        if cell:
            for j,stage,color in [(1,"Draft",D),(2,"Verify",V)]:
                vals=[np.median([r["gpu_ms"][j] for r in cell if r["k"]==k]) for k in kk]
                a.plot(kk,vals,"o-",color=color,label=stage)
            a.legend(frameon=False)
            a.set_ylabel("Historical GPU-ms / committed token")
            a.set_xlabel("Proposed length K")
            a.set_xticks(kk)
        else:
            message(a,"No qualified physical history")
        a.set_title(meth.upper())
    fig.suptitle("Qualified GPU service anchors by speculative length")
    save(fig,out,"06_round_service_demand",
         "The plotted Phase VI controls use Native P/DV, W4 and QPS 2.5. "
         "The same short profile contract supplies both DFlash points. "
         "This plot does not claim a change in optimal placement.")

    scatter=pred["predictions"]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4),layout="constrained")
    for a,key,metric in zip(axs,("ttft_ms","tpot_ms","e2e_ms"),("TTFT","TPOT","End to end"),strict=True):
        both=[]
        for m,color in MODELS.items():
            x=[(r["observed"][key]["p95"],r["predicted"][key]["p95"]) for r in scatter
               if r["model"]==m and r["observed"][key]["p95"] and r["predicted"][key]["p95"]]
            if x:
                a.scatter(*zip(*x),s=15,alpha=.48,c=color,label=m)
                both.extend(v for pair in x for v in pair)
        if both:
            a.plot([min(both),max(both)],[min(both),max(both)],"--",lw=.8,color="#333848")
            unit="ms/token" if key=="tpot_ms" else "ms"
            a.set(xscale="log",yscale="log",xlabel=f"Measured p95 ({unit})",
                  ylabel=f"Predicted p95 ({unit})")
            a.legend(frameon=False,fontsize=7)
        else:
            message(a,"No matched held-out receipts")
        a.set_title(metric)
    fig.suptitle("Held-out latency predictions")
    save(fig,out,"07_predicted_latency",
         "A point is one held-out native deployment. The plotted predictions precede all held-out starts.")

    fig,ax=plt.subplots(figsize=(5,4),layout="constrained")
    for m,color in MODELS.items():
        x=[(r["actual_attainment"],r["predicted_attainment"]) for r in scatter if r["model"]==m]
        if x:
            ax.scatter(*zip(*x),c=color,alpha=.55,s=21,label=m)
    ax.plot([0,1],[0,1],"--",color=GRAY,lw=1)
    ax.axhline(.90,ls=":",color=RED)
    ax.axvline(.90,ls=":",color=RED)
    ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel="Measured attainment",ylabel="Predicted attainment",
           title="Joint SLO attainment before deployment")
    if ax.collections:
        ax.legend(frameon=False)
    save(fig,out,"08_predicted_attainment",
         "The dotted lines show the default 90% eligibility threshold. Failed requests stay in the denominator.")

    by={(r["case"],r["policy"]):r for r in pred["choices"]}
    cases=[r["case"] for r in locked["cases"] if any(by.get((r["case"],m),{}).get("actual") for m in MODELS)]
    fig,ax=plt.subplots(figsize=(9,max(2.8,.35*len(cases)+1.3)),layout="constrained")
    for i,case in enumerate(cases):
        for j,m in enumerate(MODELS):
            r=by[case,m]
            a=r["actual"]
            if a:
                c=FAMILY[a["family"]]
                ax.scatter(j,i,s=470,marker="s",color=c,alpha=.24)
                ax.text(j,i,r["layout"]+("" if a["eligible"] else " !"),ha="center",va="center",fontsize=8)
    if cases:
        ax.set_yticks(range(len(cases)),[label(c) for c in cases])
        ax.set_xticks(range(3),list(MODELS))
        ax.set_xlim(-.6,2.6)
        ax.invert_yaxis()
    else:
        message(ax,"No held-out deployment completed")
    ax.set_title("Frozen architecture and worker selection")
    save(fig,out,"09_selected_architectures",
         "Gray denotes Agg and blue denotes P/DV. An exclamation mark denotes a measured SLO failure. "
         "A shown best-effort run does not imply predicted feasibility.")

    fig,ax=plt.subplots(figsize=(9.5,4.4),layout="constrained")
    for j,(m,color) in enumerate(MODELS.items()):
        pairs=[(i,by[case,m]["goodput_regret"]) for i,case in enumerate(cases)
               if by[case,m].get("goodput_regret") is not None and by[case,m]["actual"]["eligible"]]
        if pairs:
            ax.scatter([i+(j-1)*.19 for i,_ in pairs],[100*g for _,g in pairs],s=32,color=color,label=m)
    if ax.collections:
        ax.legend(frameon=False)
        ax.set_xticks(range(len(cases)),[label(c) for c in cases],rotation=35,ha="right",fontsize=7)
        ax.axhline(5,color=GRAY,ls=":")
    else:
        message(ax,"No SLO-eligible measured oracle")
    ax.set_ylabel("Goodput regret (%)")
    ax.set_title("Regret relative to the measured candidate oracle")
    save(fig,out,"10_oracle_regret",
         "The oracle selects from the measured correctness-qualified native set after execution. "
         "Only eligible measured selections appear. Figure 9 marks measured SLO failures.")

    fig,axes=plt.subplots(2,2,figsize=(11.7,7.2),layout="constrained")
    sustain=[c for c in cases if any(by[c,m].get("actual",{}).get("priority")=="sustained"
                                    for m in MODELS if by[c,m].get("actual"))]
    policies=("B2","B4","M1","M2","B8","B9a","B9p")
    colors=(GRAY,P,V,D,RED,"#886BB0","#394452")
    shown=set()
    lookup={r["case"]:r for r in locked["cases"]}
    panels=(
        ("SLO-goodput (requests/s)",lambda r:r["goodput"],False),
        ("TTFT p95 (ms; log scale)",lambda r:r["latency"]["ttft_ms"]["p95"],True),
        ("TPOT p95 (ms/token)",lambda r:r["latency"]["tpot_ms"]["p95"],False),
        ("End-to-end p95 (ms; log scale)",lambda r:r["latency"]["e2e_ms"]["p95"],True))
    for ax,(title,value,log) in zip(axes.flat,panels,strict=True):
        for j,key in enumerate(policies):
            for i,c in enumerate(sustain):
                r=by.get((c,key),{}).get("actual")
                if not r or value(r) is None:
                    continue
                shown.add(key)
                x=i+(j-3)*.115
                if log:
                    if value(r)>0:
                        ax.scatter(x,value(r),color=colors[j],s=27,
                                   marker="o" if r["eligible"] else "x")
                else:
                    ax.bar(x,value(r),width=.111,color=colors[j],
                           hatch=None if r["eligible"] else "//")
        if sustain:
            ax.set_xticks(range(len(sustain)),
                          [f"{lookup[c]['budget']} GPUs\nQPS {lookup[c]['qps']:g}" for c in sustain])
            if log:
                ax.set_yscale("log")
        else:
            message(ax,"No sustained held-out result")
        ax.set_ylabel(title)
    if shown:
        from matplotlib.patches import Patch
        axes[0,0].legend(handles=[Patch(color=c,label=k) for k,c in zip(policies,colors,strict=True)
                                  if k in shown],frameon=False,ncols=4,fontsize=7)
    fig.suptitle("End-to-end serving under sustained arrivals")
    save(fig,out,"11_sustained_serving",
         "Hatched bars and cross markers fail the case eligibility threshold. Identical policies may use the same physical run. "
         "Native tuned controls are B2 and B4. B8 is Graph PV/D. B9a and B9p are tuned AR Agg and PD.")

    fig,ax=plt.subplots(figsize=(7,4.7),layout="constrained")
    if sensitivity:
        r=[x for x in sensitivity if x["case"]=="g3_dflash_long_64" and x["group"]=="native"
           and float(x["burst_ms"])==150. and float(x["attainment"])>=.9]
        tt=[500.,1000.,2000.,3000.,5000.]
        tp=[10.,20.,33.,50.]
        mat=np.full((4,5),np.nan)
        for j,t in enumerate(tp):
            for i,k in enumerate(tt):
                cell=[x for x in r if float(x["ttft_ms"])==k and float(x["tpot_ms"])==t]
                if cell:
                    win=max(cell,key=lambda x:float(x["goodput"]))
                    mat[j,i]=float(win["goodput"])
                    ax.text(i,j,win["layout"],ha="center",va="center",fontsize=7)
        ax.pcolormesh(np.arange(6)-.5,np.arange(5)-.5,mat,shading="flat",cmap="Blues",alpha=.64)
        ax.set_xticks(range(5),[str(int(t)) for t in tt])
        ax.set_yticks(range(4),[str(int(t)) for t in tp])
        ax.set_xlabel("TTFT limit (ms)")
        ax.set_ylabel("TPOT limit (ms/token)")
    else:
        message(ax,"No offline threshold re-score")
    ax.set_title("SLO-dependent winner on the same trace")
    save(fig,out,"12_slo_sensitivity",
         "This offline re-score holds the E2E contract and a 150 ms burst limit fixed. Blank cells have no eligible measured arm.")

    fig,ax=plt.subplots(figsize=(6.5,3.9),layout="constrained")
    v=validate.get("equal_history",{})
    if v:
        ax.bar(list(v),[100*x["attainment_mae"] for x in v.values()],color=[P,D,V][:len(v)])
        ax.set_ylabel("Development attainment MAE (percentage points)")
    else:
        message(ax,"Equal-budget comparison is not available")
    ax.set_title("Historical sources at equal cohort count")
    save(fig,out,"13_history_comparison",
         "The validation scenarios are identical for History A, B, and C. "
         f"Each fit uses {validate.get('equal_history_train_cohorts',0)} historical cohorts, "
         "not an equal number of requests or GPU-hours.")

    fig,ax=plt.subplots(figsize=(8.8,4.4),layout="constrained")
    kinds=["M2","M2_no_k","M2_no_acceptance","M2_no_round","M2_no_uncertainty",
           "M2_arch_only","M2_worker_only","M2_without_burst"]
    values=[(m,pred["policy_metrics"][m]["all"]) for m in kinds if m in pred["policy_metrics"]]
    if values:
        rename={"M2_no_k":"No K","M2_arch_only":"Architecture only",
                "M2_worker_only":"Worker only","M2_without_burst":"No burst gap"}
        labels=[rename.get(m,m.removeprefix("M2_").replace("_"," ")) for m,_ in values]
        near=np.asarray([v["near_optimal"] for _,v in values])
        eligible=np.asarray([v["observed_eligible"] for _,v in values])
        measured=np.asarray([v["measured"] for _,v in values])
        registered=np.asarray([v["registered"] for _,v in values])
        for left,right,color,lab in (
            (0,near,D,"Eligible, within 5% of oracle"),
            (near,eligible,P,"Other eligible"),
            (eligible,measured,RED,"Measured, not eligible"),
            (measured,registered,GRAY,"No complete selection trace")):
            ax.barh(labels,right-left,left=left,color=color,label=lab)
        ax.invert_yaxis()
        ax.set_xticks(sorted(set(range(0,int(max(registered)),5))|{int(max(registered))}))
        ax.set_xlabel("Registered held-out cases")
        ax.legend(ncols=2,frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.17))
    else:
        message(ax,"No matched ablation selections")
    ax.set_title("SD-specific modeling ablation")
    save(fig,out,"14_ablation",
         "Every ablation is fixed before outcome collection. Architecture-only and worker-only restrict the candidate list. "
         "All selected arms are scored under the original case SLO, including the policy that ignores burst gaps.")

    fixed=["g3_dflash_long_repeat","g4_dflash_long_fixed","g5_dflash_long_fixed"]
    setup=[(fixed,"Fixed QPS 6.4"),(sustain,"Registered sustained loads")]
    extension=[c for c in cases if c in {"g6_dflash_long","g8_dflash_long"}]
    if extension:
        setup.append((extension,"N128 extension"))
    fig,axes=plt.subplots(1,len(setup),figsize=(5.25*len(setup),4.1),layout="constrained")
    for ax,(selected,title) in zip(axes,setup,strict=True):
        for j,method in enumerate(("B2","B4","M1","M2")):
            r=[(i,by[c,method]["actual"]) for i,c in enumerate(selected) if by.get((c,method),{}).get("actual")]
            if r:
                color=(GRAY,P,V,D)[j]
                ax.scatter([i+(j-1.5)*.11 for i,a in r],[a["goodput_per_gpu"] for _,a in r],
                           facecolors=[color if a["eligible"] else "none" for _,a in r],
                           edgecolors=color,label=method,s=42)
        if ax.collections:
            ax.legend(frameon=False,fontsize=8)
        else:
            message(ax,"No measured GPU-budget comparison")
        ax.set_xticks(range(len(selected)),[f"{lookup[c]['budget']} GPUs\nQPS {lookup[c]['qps']:g}" for c in selected])
        if selected:
            ax.set_xlim(-.38,len(selected)-.62)
        ax.set_ylabel("SLO-goodput per GPU (requests/s/GPU)")
        ax.set_title(title)
    fig.suptitle("Deployment scaling under registered load contracts")
    save(fig,out,"15_gpu_budget",
         "Fixed load uses the same held-out bank and N128 arrival trace. Sustained cases have at least 180 seconds of arrivals. "
         "Open points fail the applicable SLO threshold. The optional N128 extension is short screening, not sustained capacity.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("track-a","evaluation","lock","validation","physical","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--sensitivity",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,
                        "font.size":10,"pdf.fonttype":42})
    track_a(read(a.track_a),a.out)
    if a.sensitivity:
        with a.sensitivity.open() as f:
            sensitivity=list(csv.DictReader(f))
    else:
        sensitivity=[]
    track_b(read(a.evaluation),read(a.lock),read(a.validation),read(a.physical),a.out,sensitivity)


if __name__=="__main__":
    main()
