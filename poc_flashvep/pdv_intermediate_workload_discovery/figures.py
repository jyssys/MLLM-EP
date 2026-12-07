"""Build advisor figures and retain the exact plotted values."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


C=dict(P="#268b69", D="#0579ae", PD="#506ab7", V="#c45a13", Other="#82919e", Missing="#aaaeb3")


def write(out,name,fig,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/(name+".csv")).open("x") as f:
        table=csv.DictWriter(f,fieldnames=keys)
        table.writeheader()
        table.writerows(rows)
    fig.savefig(out/(name+".png"),dpi=190,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def style():
    plt.rcParams.update({"font.size":10,"axes.labelcolor":"#172b3e","text.color":"#172b3e",
        "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
        "axes.grid":True,"grid.alpha":.16,"axes.axisbelow":True,"pdf.fonttype":42})


def v_time(parts):
    return sum(x for key,x in parts.items() if key.startswith("v_"))


def audited(out,recon):
    rows=[]
    for x in recon["traces"]:
        p=x["path_means_s"]
        rows.append(dict(pair=x["pair"],PD=p["pd"],V=v_time(p),other=p["host"]+p.get("cross_role_overlap",0),
            host_v=x["v_share_from_means"],offered=x["offered"],sha256=x["sha256"],
            evidence="REANALYSED_NATIVE_HOST_TRACE"))
    a,ax=plt.subplots(figsize=(8.2,3.25),layout="constrained")
    for j,r in enumerate(rows):
        total=r["PD"]+r["V"]+r["other"]
        left=0.
        for k,color in (("PD",C["PD"]),("V",C["V"]),("other",C["Other"])):
            ax.barh(j,r[k]/total,left=left,color=color,label=k if j==0 else None)
            left+=r[k]/total
        ax.text(1.02,j,f'{100*r["host_v"]:.1f}% V · {total:.2f} s',va="center",fontsize=8)
    ax.set(yticks=range(len(rows)),yticklabels=[r["pair"] for r in rows],xlim=(0,1.27),
           title="Revalidated request critical paths",xlabel="Share of mean exposed request time")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(frameon=False,ncols=3,loc="lower right")
    write(out,"01_revalidated_critical_path",a,rows)

    rows=[]
    for x in recon["traces"]:
        w=x["token_and_work"]
        rows.append(dict(pair=x["pair"],generator=w["d_output_tokens"]["mean"],
            verifier_input=w["v_input_tokens"]["mean"]+w["v_verdict_input_tokens"]["mean"],
            verifier_output=w["v_output_tokens"]["mean"],groups=w["v_groups"]["mean"],
            candidates=w["v_candidates"]["mean"],http=w["v_http_calls"]["mean"],source=x["sha256"]))
    a,(ax,ac)=plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
    for i,(k,title,co) in enumerate((("generator","G output",C["PD"]),("verifier_input","V input",C["P"]),
                                      ("verifier_output","V output",C["V"]))):
        ax.bar([t+.22*(i-1) for t in range(len(rows))],[r[k] for r in rows],
               width=.21,color=co,label=title)
    for i,(k,title,co) in enumerate((("groups","V groups",C["PD"]),("candidates","V candidates",C["P"]),
                                      ("http","V HTTP calls",C["V"]))):
        ac.bar([t+.22*(i-1) for t in range(len(rows))],[r[k] for r in rows],
               width=.21,color=co,label=title)
    for q in (ax,ac):
        q.set(xticks=range(len(rows)),xticklabels=[r["pair"] for r in rows])
        q.legend(frameon=False)
    ax.set(yscale="log",ylabel="Mean tokens per completed request",title="Real token work (zero has no bar)")
    ac.set(ylabel="Mean count per completed request",title="Groups, candidates, and HTTP calls")
    write(out,"02_original_token_work",a,rows)


def short_name(r):
    label={"gen_v":"PD/V","agg2":"Agg DP2","p_dv":"P/DV","pv_d":"PV/D",
           "agg3":"Agg DP3","p_d_v":"Full PDV","pd2v":"2PD/1V","agg4":"Agg DP4",
           "pd2v2":"2PD/2V","pd3v":"3PD/1V"}
    return label.get(r["case"],r["case"])


def shares(out,runs,recon,qualified):
    rows=[dict(label=x["pair"]+" (archived)",host=x["v_share_from_means"],device=None,
               quality="Historical, see scope",sha256=x["sha256"],evidence="REANALYSED_NATIVE_HOST_TRACE")
          for x in recon["traces"]]
    for x in runs:
        if not x["valid_verifier_run"] or x["host_v_share"] is None:
            continue
        rows.append(dict(label=x["experiment"].removeprefix("pdvi_")+" / "+x["arm"],
            host=x["host_v_share"],device=x["physical_share"],
            quality="Qualified policy" if x["path"] in qualified else "Not quality-qualified for promotion",
            sha256=x["sha256"],evidence=x["scope"]))
    a,ax=plt.subplots(figsize=(10,max(4,1.3+.35*len(rows))),layout="constrained")
    ax.axvspan(.4,.6,color="#85cfa6",alpha=.17)
    for at in (.2,.4,.6,.8):
        ax.axvline(at,color="#9cabaf",lw=.7)
    seen=set()
    for i,r in enumerate(rows):
        q=r["quality"]=="Qualified policy"
        for k,marker,color in (("host","o",C["PD"]),("device","D",C["V"])):
            if r[k] is None:
                continue
            label={"host":"Host critical path","device":"Qualified device kernel-active share"}[k]
            ax.scatter(r[k],i,marker=marker,edgecolors=color,facecolors=color if q else "white",
                       s=52,zorder=3,label=label if label not in seen else None)
            seen.add(label)
    ax.set(yticks=range(len(rows)),yticklabels=[r["label"] for r in rows],xlim=(0,1.02),
           title="Verification cost is a continuum",xlabel="Verification share (solid markers: quality-qualified)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right")
    write(out,"03_verification_continuum",a,rows)


def quality(out,fixed,runs,qualified):
    groups={};rows=[]
    for x in fixed:
        s=x["summary"]
        if "valid_verdict" not in s:
            continue
        name=x["path"].split("/",1)[0].removeprefix("pdvi_").split("_contract",1)[0]
        if "_held_" in name or x["mode"]!="natural" or s["offered"]!=24 or x["path"].startswith("pdvi_think14_contract_s2"):
            continue
        r=dict(series=name,budget=x["budget"],cost=x["fixed_total_wall_s"]/s["offered"],
               accuracy=s["first_error_exact"]/s["offered"],valid=s["valid_verdict"]/s["offered"],
               evidence="MEASURED_FIXED_PROCESSBENCH",source=x["sha256"])
        rows.append(r);groups.setdefault(name,[]).append(r)
    a,(ax,ac)=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for name,items in groups.items():
        arow=sorted(items,key=lambda r:r["budget"])
        ax.plot([r["cost"] for r in arow],[r["accuracy"] for r in arow],"-o",ms=4,label=name)
    ax.set(title="Fixed first-error benchmark",xlabel="Wave wall seconds / offered candidate",ylabel="First-error exact accuracy",ylim=(-.03,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if groups: ax.legend(frameon=False)
    for x in runs:
        if not x["complete"]:
            continue
        r=dict(series=x["case"]+" / "+x["arm"],budget=x["settings"].get("v_max_tokens"),
               cost=v_time(x["phase_exposed_s"]),accuracy=x["accuracy"],
               valid=x["verified"]/x["offered"] if x["valid_verifier_run"] else None,
               evidence="MEASURED_NATIVE_FINAL_ACCURACY",source=x["sha256"])
        rows.append(r)
        ok=x["path"] in qualified
        ac.scatter(r["cost"],r["accuracy"],marker="o" if x["valid_verifier_run"] else "s",
                   s=44,edgecolors=C["V"] if x["valid_verifier_run"] else C["PD"],
                   facecolors=C["V"] if ok else "white")
        ac.annotate(x["arm"],(r["cost"],r["accuracy"]),xytext=(3,3),textcoords="offset points",fontsize=7)
    ac.set(title="End-to-end cost and quality",xlabel="Mean exposed verification seconds / completed request",
           ylabel="Final accuracy (all offered requests)",ylim=(0,1.02))
    ac.yaxis.set_major_formatter(PercentFormatter(1))
    if not runs: ac.text(.5,.5,"NOT_MEASURED",transform=ac.transAxes,ha="center",color=C["Missing"])
    write(out,"04_verification_quality_cost",a,rows)


def device(out,runs,receipts):
    rows=[]
    index={d["result"]:d for d in receipts}
    for r in runs:
        if r.get("device_receipt") not in index:
            continue
        dev=index[r["device_receipt"]]
        items=r["phase_exposed_s"]
        mapped={"p":"P","d":"D","agg":"PD","v":"V"}
        host=dict(P=items.get("p",0),D=items.get("d",0),PD=items.get("pd",0),V=v_time(items),
                  Other=items.get("host",0)+items.get("cross_role_overlap",0))
        kernels=({mapped[k]:n for k,n in dev["activity"]["role_seconds"].items()}
                 if r["physical_share"] is not None else {})
        for name,values in (("Exposed Host",host),("Device kernel union",kernels)):
            for role in ("P","D","PD","V","Other"):
                rows.append(dict(run=r["experiment"],source=r["sha256"],measurement=name,
                    role=role,seconds=values.get(role,0) if values else None,
                    share=values.get(role,0)/sum(values.values()) if values and sum(values.values())>0 else None,
                    evidence="MEASURED_HOST" if values is host else
                    ("QUALIFIED_DEVICE" if kernels else "NOT_MEASURED_OR_DIAGNOSTIC")))
    if not rows:
        return
    a,ax=plt.subplots(figsize=(8.4,max(3,1.5+.38*len(rows)/5)),layout="constrained")
    labels=[]
    for i in range(0,len(rows),5):
        g=rows[i:i+5];left=0
        for j,r in enumerate(g):
            if r["share"] is None: continue
            ax.barh(i//5,r["share"],left=left,color=C[r["role"]],label=r["role"] if i==0 else None)
            if r["role"]=="V" and r["share"]>.065:
                ax.text(left+r["share"]/2,i//5,f'{100*r["share"]:.1f}%',ha="center",va="center",
                        color="white",fontsize=8,fontweight="bold")
            left+=r["share"]
        if not left: ax.text(.02,i//5,"NOT_MEASURED / DIAGNOSTIC",va="center",color=C["Missing"])
        labels.append(g[0]["run"].removeprefix("pdvi_")+" · "+g[0]["measurement"])
    ax.set(yticks=range(len(labels)),yticklabels=labels,title="Exposed time and device demand are different measurements",
           xlabel="Share of the stated measurement",xlim=(0,1.02))
    ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncols=5,loc="upper center",bbox_to_anchor=(.5,-.22))
    write(out,"05_physical_vs_exposed",a,rows)


def curves(out,paths):
    rows=[]
    for p in paths:
        q=json.loads(p.read_text())
        for c in q["cells"]:
            if not c["succeeded"]:
                continue
            rows.append(dict(phase=c["phase"],length=c["bucket"],width=c["submitted_batch"],
                p95_s=c["latency_ms"]["p95"]/1000,rate=c["throughput"]["p50"],
                iteration_tokens=c["observed_iteration_tokens"]["p50"],
                successes=c["succeeded"],attempts=c["attempts"],source=p.parent.name+" / "+q["source_sha256"],
                warm=q.get("warm_waves_per_cell",1),known_jit_free=c.get("known_jit_free"),
                jitter_flag="P WIDTH 2: observed JIT near timing window" if c["phase"]=="P" and
                    c["bucket"]=="typical" and c["submitted_batch"]==2 and not c.get("known_jit_free") else ""))
    if not rows:return
    with plt.rc_context({"font.size":9}):
        fig,axes=plt.subplots(2,4,figsize=(13,5.6),layout="constrained")
        for i,(phase,unit) in enumerate((("P","input tokens/s"),("D","output tokens/s"),
                                       ("V_SCORE","candidates/s"),("V_GENERATIVE","output tokens/s"))):
            used=0
            for r in sorted({(a["length"],a["source"]) for a in rows if a["phase"]==phase}):
                data=sorted((a for a in rows if a["phase"]==phase and (a["length"],a["source"])==r),
                            key=lambda x:x["width"])
                label=r[0]+(" (rewarm)" if data[0]["warm"]>=4 else "")
                for ax,v in zip(axes[:,i],("rate","p95_s"),strict=True):
                    ax.plot([d["width"] for d in data],[d[v] for d in data],
                            "--o" if data[0]["warm"]>=4 else "-o",ms=4,label=label,
                            color=(C["PD"],C["V"],C["P"],"#80588e")[used%4])
                    if v=="p95_s":
                        for d in data:
                            if d["jitter_flag"]:
                                ax.annotate("JIT diagnostic",(d["width"],d[v]),xytext=(8,-15),
                                            textcoords="offset points",fontsize=8)
                used+=1
            axes[0,i].set(ylabel=unit,title={"V_SCORE":"V scoring","V_GENERATIVE":"V generative"}.get(phase,phase))
            if axes[0,i].lines: axes[0,i].legend(frameon=False)
            else: axes[0,i].text(.5,.5,"NOT_MEASURED",transform=axes[0,i].transAxes,ha="center")
            axes[1,i].set(ylabel="Wave p95 (s)",xlabel="Submitted wave width")
            for ax in axes[:,i]:
                ax.set_xscale("log",base=2);ax.set_xticks([1,4,16,64],["1","4","16","64"])
        fig.suptitle("Stage-specific Native batching curves · closed-wave microbenchmark")
        write(out,"11_native_stage_batching",fig,rows)


def queue(out,runs):
    rows=[]
    for r in runs:
        data=r["sustained"]
        for j,w in enumerate(data["interior_windows"]):
            cuts=data["interior_fractions"]
            rows.append(dict(run=r["path"],placement=short_name(r),qps=r["qps"],n=r["offered"],window=j+1,
                elapsed_left_s=cuts[j]*data["observation_horizon_s"],
                elapsed_right_s=cuts[j+1]*data["observation_horizon_s"],
                outstanding_v_start=w["v_outstanding_start"],outstanding_v_end=w["v_outstanding_end"],
                outstanding_user_start=w["unsettled_start"],outstanding_user_end=w["unsettled_end"],
                final_p95_s=w["final_p95_ms"]/1000 if w["final_p95_ms"] is not None else None,
                horizon_s=data["observation_horizon_s"],scope_status=data["label"],source=r["sha256"]))
    if not rows:return
    f,axes=plt.subplots(1,2,figsize=(10.2,3.7),layout="constrained")
    for r in runs:
        take=sorted((a for a in rows if a["run"]==r["path"]),key=lambda a:a["window"])
        if not take:continue
        label=short_name(r)+f" · {r['qps']:g}/s N{r['offered']}"
        axes[0].plot([take[0]["elapsed_left_s"]]+[a["elapsed_right_s"] for a in take],
                     [take[0]["outstanding_v_start"]]+[a["outstanding_v_end"] for a in take],"-o",label=label)
        axes[1].plot([(a["elapsed_left_s"]+a["elapsed_right_s"])/2 for a in take],
                     [a["final_p95_s"] for a in take],"-o",label=label)
    axes[0].set(ylabel="Unsettled V RPCs (queued or in service)",xlabel="Elapsed time (s)",title="Verification backlog")
    axes[1].set(ylabel="Final latency p95 (seconds)",xlabel="Elapsed time (s)",title="Arrival-window latency")
    axes[0].legend(frameon=False)
    f.suptitle("Verification pressure inside active offered load · measured Host traces")
    write(out,"06_queue_accumulation",f,rows)


def placements(out,runs,*,deadline):
    # Only panels explicitly designated by the caller are plotted. Never
    # combine different Search policies or sample sizes within a panel.
    groups={}
    for r in runs:
        groups.setdefault((r["arrival_input_key"],r["policy_key"],tuple(r["physical_gpus"])),[]).append(r)
    rows=[]
    for group,values in groups.items():
        if len({tuple(r["layout"]) for r in values})<2:continue
        for r in values:
            d=r["deadline"][str(deadline)]
            rows.append(dict(panel=str(group[0][:7])+" · "+r["arm"],case=short_name(r),qps=r["qps"],
                gpu_count=len(r["physical_gpus"]),declared_layout=" / ".join(r["layout"]),offered=r["offered"],
                final_p95_s=r["final_ms"]["p95"]/1000 if r["final_ms"]["p95"] is not None else None,
                correct_verified_goodput=d["correct_completion_goodput"],d_pass=d["n"]/r["offered"],
                decode=r["interactive"]["decode_pass"]/r["offered"],sha256=r["sha256"]))
    if not rows:return
    f,axes=plt.subplots(1,3,figsize=(12,max(3,1.6+.29*len(rows))),layout="constrained")
    for ax,key,label in zip(axes,("final_p95_s","correct_verified_goodput","decode"),
                           ("Final answer p95 (s)",f"Correct verified/s · {deadline} s deadline","Internal Decode pass"),strict=True):
        j=list(range(len(rows)))
        ax.barh(j,[x[key] if x[key] is not None else 0 for x in rows],color=C["PD"])
        labels=[x["case"]+f" · {x['gpu_count']} GPUs · {x['qps']:g}/s · "+x["panel"] for x in rows]
        ax.set(yticks=j,yticklabels=labels if ax is axes[0] else [],xlabel=label)
        ax.invert_yaxis()
    axes[-1].xaxis.set_major_formatter(PercentFormatter(1))
    f.suptitle("Same-budget Native placement comparisons · distinct panels are not a single comparison")
    write(out,"07_same_budget_placements",f,rows)


def factorial(out,specs):
    rows=[]
    for p in specs:
        result=json.loads(p.read_text())
        for key,r in result["arms"].items():
            case="Aggregated" if key in ("A","B") else "Hybrid"
            policy="Original" if key in ("A","C") else "Optimized"
            rows.append(dict(panel=p.stem,arm=key,placement=case,policy=policy,
                accuracy=r["accuracy"],final_p95=r["final_p95_ms"]/1000 if r["final_p95_ms"] is not None else None,
                correct_verified_goodput=r["deadline"]["correct_completion_goodput"],
                deadline_pass=r["deadline"]["n"]/r["offered"],verified=r["verified"],
                offered=r["offered"],eligible=r["eligible"],source=r["path"]))
    if not rows:return
    panels=list(dict.fromkeys(r["panel"] for r in rows))
    f,axes=plt.subplots(len(panels),3,squeeze=False,figsize=(10.7,3.5*len(panels)),layout="constrained")
    for i,panel in enumerate(panels):
        vals=[r for r in rows if r["panel"]==panel]
        for j,(key,title) in enumerate((("final_p95","Final p95 (s)"),("correct_verified_goodput","Correct verified/s"),
                                        ("deadline_pass","Verified within deadline"))):
            ax=axes[i,j]
            ax.set(title=title,xticks=range(4),xticklabels=["A\nAgg/orig","B\nAgg/opt","C\nHybrid/orig","D\nHybrid/opt"])
            for n,x in enumerate(vals):
                if x[key] is not None:
                    ax.bar(n,x[key],color=C["PD"] if x["policy"]=="Original" else C["V"],
                           hatch=None if x["eligible"] else "//")
            if j==2:
                ax.axhline(.9,color="#506070",ls="--")
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    f.suptitle("Verification algorithm vs placement · measured; hatched = deadline / warm gate failed")
    write(out,"08_algorithm_and_system_factorial",f,rows)


def regimes(out,runs,qualified):
    groups={}
    for r in runs:
        k=(r["arrival_input_key"],r["policy_key"],tuple(r["physical_gpus"]))
        groups.setdefault(k,[]).append(r)
    rows=[]
    for key,x in groups.items():
        if len({tuple(z["layout"]) for z in x})<2:continue
        eligible=[r for r in x if r["path"] in qualified and r["qualified"] and r["deadline"]["30"]["n"]/r["offered"]>=.9]
        if eligible:
            rep=min(eligible,key=lambda r:(-r["deadline"]["30"]["correct_completion_goodput"],
                                           r["final_ms"]["p95"],r["path"]))
            verdict=short_name(rep)
        else:
            rep=next((z for z in x if z["case"].startswith("agg")),x[0])
            verdict="No qualified placement in this panel"
        rows.append(dict(pair=rep["verifier_revision"],cell=key[0],qps=rep["qps"],
                         share=rep["host_v_share"],verdict=verdict,policy=rep["arm"],
                         path=rep["path"],source=rep["sha256"],candidates=len(x)))
    if not rows:return
    f,ax=plt.subplots(figsize=(8.8,4.5),layout="constrained")
    ax.axhspan(.4,.6,color="#85cfa6",alpha=.16)
    emitted=set()
    for r in rows:
        label=r["verdict"];ok=not label.startswith("No ")
        if r["share"] is None:continue
        ax.scatter(r["qps"],r["share"],marker="o" if ok else "x",color=C["PD"] if ok else C["Missing"],
                   s=52,label=label if label not in emitted else None)
        emitted.add(label)
    ax.set(title="Observed placement regimes · no interpolated cells",xlabel="Offered user requests/s",
           ylabel="Observed exposed V share (not device demand)",ylim=(0,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if emitted:ax.legend(frameon=False,loc="best")
    write(out,"09_workload_regimes",f,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("summary","audit","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--curve",type=Path,action="append",default=[])
    p.add_argument("--continuum",action="append",default=[])
    p.add_argument("--quality",action="append",default=[])
    p.add_argument("--qualified",action="append",default=[])
    p.add_argument("--queues",action="append",default=[])
    p.add_argument("--placement",action="append",default=[])
    p.add_argument("--factorial",type=Path,action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    style()
    xs=json.loads(a.summary.read_text())
    recon=json.loads(a.audit.read_text())
    def keep(patterns):
        return [r for r in xs["runs"] if any(x in r["path"] for x in patterns)]
    audited(a.out,recon)
    shares(a.out,keep(a.continuum),recon,set(a.qualified))
    quality(a.out,xs["fixed"],keep(a.quality),set(a.qualified))
    device(a.out,xs["runs"],xs["device"])
    curves(a.out,a.curve)
    queue(a.out,keep(a.queues))
    placements(a.out,keep(a.placement),deadline=30)
    factorial(a.out,a.factorial)
    regimes(a.out,keep(a.placement),set(a.qualified))


if __name__=="__main__":
    main()
