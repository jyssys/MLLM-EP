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
        table=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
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
    name=label.get(r["case"]," / ".join(r["layout"]) if r["case"]=="native" else r["case"])
    if r["case"].startswith("agg"):
        for suffix,hint in (("_affinity","affinity"),("_pool","pooled V"),("_batch","coalesced V")):
            if r["arm"].endswith(suffix):
                return name+" · "+hint
    return name


PAIR_LABELS={
    "m1":"8B + Scoring 7B",
    "m2":"8B + ThinkPRM 14B",
    "m3":"14B + Scoring 7B",
    "m4":"14B + ThinkPRM 14B",
    "m5":"14B + Reward 34B",
}


def search_name(r):
    p=r["policy"]
    if p.get("algorithm")=="cot":
        return "CoT"
    if p.get("self_consistency"):
        return f"Self-consistency {p['width']}"
    if p.get("algorithm")=="bon":
        return f"BoN{p['width']}"
    if p.get("algorithm")=="beam":
        return f"Beam{p['width']} / interval {p['verify_every']}"
    return r["arm"]


def continuum_name(r):
    k=r["experiment"]
    search=search_name(r)
    if k.startswith("pdvi_think15_api_"):
        return f"1.5B ThinkPRM · {search} · API {r['policy']['v_max_tokens']:,}"
    if k.startswith("pdvi_think15_finalquality_"):
        return f"1.5B ThinkPRM · {search} · natural"
    if k.startswith("pdvi_prm_api_quality_"):
        return f"7B Scoring PRM · {search}"
    if "omni" in k:
        return f"7B Scoring PRM · {search} · Omni-MATH"
    if r.get("device_receipt") and r["settings"].get("verifier")=="prm":
        return f"7B Scoring PRM · {search} · {short_name(r)} at {r['qps']:g}/s"
    return k.removeprefix("pdvi_")+" / "+r["arm"]


def shares(out,runs,recon,qualified):
    rows=[dict(label=PAIR_LABELS.get(x["pair"].lower(),x["pair"])+" (archived)",
               host=x["v_share_from_means"],device=None,
               quality="Historical, see scope",sha256=x["sha256"],evidence="REANALYSED_NATIVE_HOST_TRACE")
          for x in recon["traces"]]
    for x in runs:
        if not x["valid_verifier_run"] or x["host_v_share"] is None:
            continue
        rows.append(dict(label=continuum_name(x),trace=x["path"],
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
            if k=="host" and "/gen_v/paper" in r.get("trace",""):
                ax.annotate(f"{100*r[k]:.2f}%",(r[k],i),xytext=(8,0),
                            textcoords="offset points",va="center",fontsize=8,color=C["PD"])
    ax.set(yticks=range(len(rows)),yticklabels=[r["label"] for r in rows],xlim=(0,1.02),
           title="Observed verification shares · shaded: 40–60%",
           xlabel="Verification share (solid markers: quality-qualified)")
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
    live=[]
    for x in runs:
        if not x["complete"]:
            continue
        ok=x["path"] in qualified and x["qualified"]
        r=dict(series=x["case"]+" / "+x["arm"],budget=x["settings"].get("v_max_tokens"),
               cost=v_time(x["phase_exposed_s"]),accuracy=x["accuracy"],
               valid=x["verified"]/x["offered"] if x["valid_verifier_run"] else None,
               matched_test_panel=x["arrival_input_key"],generator_revision=x["generator_revision"],
               offered=x["offered"],quality_qualified=ok,frontier=False,
               evidence="MEASURED_NATIVE_FINAL_ACCURACY",source=x["sha256"])
        live.append(r)
        ac.scatter(r["cost"],r["accuracy"],marker="o" if x["valid_verifier_run"] else "s",
                   s=44,edgecolors=C["V"] if x["valid_verifier_run"] else C["PD"],
                   facecolors=C["V"] if ok else "white")
        labels={"cot":("CoT",(6,8)),"sc2":("Self-consistency 2",(6,-12)),
                "bon2_prm":("7B Scoring PRM",(10,18)),"paper8192":("ThinkPRM 8,192",(-70,8)),
                "paper2048":("ThinkPRM 2,048",(8,-12))}
        label,offset=labels.get(x["arm"],(x["arm"],(3,3)))
        ac.annotate(label,(r["cost"],r["accuracy"]),xytext=offset,textcoords="offset points",fontsize=7)
    panels={}
    for r in live:
        if r["quality_qualified"]:
            panels.setdefault((r["matched_test_panel"],r["generator_revision"]),[]).append(r)
    shown=False
    for panel in panels.values():
        front=[r for r in panel if not any(t["cost"]<=r["cost"] and t["accuracy"]>=r["accuracy"]
                and (t["cost"]<r["cost"] or t["accuracy"]>r["accuracy"]) for t in panel)]
        for r in front:
            r["frontier"]=True
        if len(front)>1:
            f=sorted(front,key=lambda r:r["cost"])
            ac.plot([r["cost"] for r in f],[r["accuracy"] for r in f],":",color=C["Missing"],
                    label="Within-panel qualified frontier" if not shown else None)
            shown=True
    if shown:
        ac.legend(frameon=False)
    ac.set(title="End-to-end cost and quality",xlabel="Mean exposed verification seconds / completed request",
           ylabel="Final accuracy (all offered requests)",ylim=(0,1.02))
    ac.yaxis.set_major_formatter(PercentFormatter(1))
    if not runs: ac.text(.5,.5,"NOT_MEASURED",transform=ac.transAxes,ha="center",color=C["Missing"])
    write(out,"04_verification_quality_cost",a,rows+live)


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
        device_label="Device kernel union"
        if dev["activity"].get("window_only"):
            device_label+=f" ({dev['activity']['end_s']-dev['activity']['start_s']:.0f} s slice)"
        for name,values in (("Exposed Host",host),(device_label,kernels)):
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
        series=next((v for k,v in (("g8","8B"),("g14","14B"),("prm","7B PRM"),
            ("think15","1.5B ThinkPRM")) if p.parent.name.startswith("pdvi_"+k)),p.parent.name)
        for c in q["cells"]:
            if not c["succeeded"]:
                continue
            historical_p2=(p.parent.name=="pdvi_g8_phase_curve_s1" and
                           (c["phase"],c["bucket"],c["submitted_batch"])==("P","typical",2))
            jit=c.get("known_jit_free") is False or historical_p2
            rows.append(dict(series=series,phase=c["phase"],length=c["bucket"],width=c["submitted_batch"],
                p95_s=c["latency_ms"]["p95"]/1000,rate=c["throughput"]["p50"],
                iteration_tokens=c["observed_iteration_tokens"]["p50"],
                successes=c["succeeded"],attempts=c["attempts"],source=p.parent.name+" / "+q["source_sha256"],
                warm=q.get("warm_waves_per_cell",1),known_jit_free=c.get("known_jit_free"),
                jitter_flag="JIT observed during the sample window" if jit else ""))
    if not rows:return
    with plt.rc_context({"font.size":9}):
        fig,axes=plt.subplots(2,4,figsize=(13,5.6),layout="constrained")
        for i,(phase,unit) in enumerate((("P","input tokens/s"),("D","output tokens/s"),
                                       ("V_SCORE","candidates/s"),("V_GENERATIVE","output tokens/s"))):
            used=0
            for r in sorted({(a["length"],a["source"]) for a in rows if a["phase"]==phase}):
                data=sorted((a for a in rows if a["phase"]==phase and (a["length"],a["source"])==r),
                            key=lambda x:x["width"])
                label=data[0]["series"]+" · "+r[0]+(" (rewarm)" if data[0]["warm"]>=4 else "")
                color=(C["PD"],C["V"],C["P"],"#80588e")[used%4]
                for ax,v in zip(axes[:,i],("rate","p95_s"),strict=True):
                    ax.plot([d["width"] for d in data],[d[v] if not d["jitter_flag"] else float("nan") for d in data],
                            "--o" if data[0]["warm"]>=4 else "-o",ms=4,label=label,color=color)
                    flagged=[d for d in data if d["jitter_flag"]]
                    if flagged:
                        ax.scatter([d["width"] for d in flagged],[d[v] for d in flagged],
                                   marker="x",color=color,s=25)
                used+=1
            axes[0,i].set(ylabel=unit,title={"V_SCORE":"V scoring","V_GENERATIVE":"V generative"}.get(phase,phase))
            if axes[0,i].lines: axes[0,i].legend(frameon=False)
            else: axes[0,i].text(.5,.5,"NOT_MEASURED",transform=axes[0,i].transAxes,ha="center")
            axes[1,i].set(ylabel="Wave p95 (s)",xlabel="Submitted wave width")
            for ax in axes[:,i]:
                ax.set_xscale("log",base=2);ax.set_xticks([1,4,16,64],["1","4","16","64"])
        fig.suptitle("Stage-specific Native batching curves · closed-wave microbenchmark · × JIT diagnostic")
        write(out,"11_native_stage_batching",fig,rows)


def queue(out,runs,root):
    from .collect import raw
    from .queue_bins import by_window

    rows=[]; native=[]
    for r in runs:
        data=r["sustained"]
        cuts=data["interior_fractions"]
        bounds=[x*data["observation_horizon_s"] for x in cuts]
        for j,w in enumerate(data["interior_windows"]):
            rows.append(dict(run=r["path"],placement=short_name(r),qps=r["qps"],n=r["offered"],window=j+1,
                elapsed_left_s=bounds[j],elapsed_right_s=bounds[j+1],
                outstanding_v_start=w["v_outstanding_start"],outstanding_v_end=w["v_outstanding_end"],
                outstanding_user_start=w["unsettled_start"],outstanding_user_end=w["unsettled_end"],
                final_p95_s=w["final_p95_ms"]/1000 if w["final_p95_ms"] is not None else None,
                horizon_s=data["observation_horizon_s"],scope_status=data["label"],source=r["sha256"],
                evidence="MEASURED_HOST_RPC_WINDOW"))
        if root and r["settings"].get("counter_period"):
            for (j,role),window in by_window(raw(root/r["path"]),bounds).items():
                native.append(dict(run=r["path"],placement=short_name(r),qps=r["qps"],n=r["offered"],
                    window=j+1,native_role=role,source=r["sha256"],evidence="SAMPLED_NATIVE_SEQUENCE_QUEUE",
                    **window))
    if not rows:return
    shape=(2,2) if native else (1,3)
    f,grid=plt.subplots(*shape,
        figsize=(11.2,7.2) if native else (13.2,3.9),layout="constrained")
    axes=grid.ravel()
    for r in runs:
        take=sorted((a for a in rows if a["run"]==r["path"]),key=lambda a:a["window"])
        if not take:continue
        label=short_name(r)+f" · {r['qps']:g}/s N{r['offered']}"
        edges=[take[0]["elapsed_left_s"]]+[a["elapsed_right_s"] for a in take]
        plotted=axes[0].plot(edges,[take[0]["outstanding_user_start"]]+[a["outstanding_user_end"] for a in take],
                             "-o",label=label)
        color=plotted[0].get_color()
        axes[1].plot(edges,[take[0]["outstanding_v_start"]]+[a["outstanding_v_end"] for a in take],
                     "-o",color=color)
        axes[2].plot([(a["elapsed_left_s"]+a["elapsed_right_s"])/2 for a in take],
                     [a["final_p95_s"] for a in take],"-o",color=color)
        if native:
            for role,marker in (("p","^"),("d","s"),("agg","D"),("v","o")):
                sub=sorted((a for a in native if a["run"]==r["path"] and a["native_role"]==role),
                           key=lambda a:a["window"])
                if sub:
                    axes[3].plot([(a["sampled_start_s"]+a["sampled_end_s"])/2 for a in sub],
                        [a["native_queue_mean_ms"] for a in sub],marker=marker,color=color,
                        linestyle="-" if role=="v" else "--",label=short_name(r)+" · "+("PD" if role=="agg" else role.upper()))
    axes[0].set(ylabel="Unsettled user requests",xlabel="Elapsed time (s)",title="User backlog")
    axes[1].set(ylabel="Unsettled V RPCs (queued or in service)",xlabel="Elapsed time (s)",title="Verification backlog")
    axes[2].set(ylabel="Final latency p95 (seconds)",xlabel="Elapsed time (s)",title="Arrival-window latency")
    if native:
        axes[3].set(ylabel="Mean delay per completed sequence (ms)",xlabel="Sample-window midpoint (s)",
                    title="Sampled Native queue")
        axes[3].legend(frameon=False,fontsize=7)
    axes[0].legend(frameon=False)
    f.suptitle("Verification pressure inside active offered load · measured Host traces")
    write(out,"06_queue_accumulation",f,rows+native)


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
            rows.append(dict(panel=str(group[0][:7]),case=short_name(r),search=search_name(r),qps=r["qps"],
                gpu_count=len(r["physical_gpus"]),declared_layout=" / ".join(r["layout"]),offered=r["offered"],
                final_p95_s=r["final_ms"]["p95"]/1000 if r["final_ms"]["p95"] is not None else None,
                correct_verified_goodput=d["correct_completion_goodput"],d_pass=d["n"]/r["offered"],
                decode=r["interactive"]["decode_pass"]/r["offered"],sha256=r["sha256"]))
    if not rows:return
    f,axes=plt.subplots(1,3,figsize=(12,max(3,1.6+.29*len(rows))),layout="constrained")
    for ax,key,label in zip(axes,("final_p95_s","correct_verified_goodput","decode"),
                           ("Final answer p95 (s)",f"Correct verified/s · {deadline} s deadline","Internal Decode pass"),strict=True):
        j=list(range(len(rows)))
        measured=[(i,x[key]) for i,x in enumerate(rows) if x[key] is not None]
        if measured:
            ax.barh([x[0] for x in measured],[x[1] for x in measured],color=C["PD"])
        for i,r in enumerate(rows):
            if r[key] is None:
                ax.annotate("NOT_MEASURED",(0,i),xytext=(4,0),textcoords="offset points",va="center",fontsize=7)
        labels=[f"{x['case']} · {x['search']} · {x['qps']:g}/s, N{x['offered']}" for x in rows]
        ax.set(yticks=j,yticklabels=labels if ax is axes[0] else [],xlabel=label)
        ax.invert_yaxis()
    axes[-1].xaxis.set_major_formatter(PercentFormatter(1))
    f.suptitle("Same-budget Native placement comparisons · distinct panels are not a single comparison")
    write(out,"07_same_budget_placements",f,rows)


def factorial(out,specs):
    rows=[]
    for p in specs:
        result=json.loads(p.read_text())
        run=result["arms"]["A"]["path"].split("/")[0]
        panel_labels={
            "pdvi_think14_factorial_cal_s1":"ThinkPRM-14B · contract and cap",
            "pdvi_think15_api_factorial_cal_s2":"ThinkPRM-1.5B · API cap",
            "pdvi_m1_scoring_factorial_cal4g_s1":"Scoring PRM · interval calibration",
            "pdvi_m1_scoring_factorial_held4g_s2":"Scoring PRM · interval held-out",
        }
        for key,r in result["arms"].items():
            case="Aggregated" if key in ("A","B") else "Hybrid"
            policy="Original" if key in ("A","C") else "Optimized"
            rows.append(dict(panel=p.stem,panel_name=panel_labels.get(run,run),arm=key,placement=case,policy=policy,
                accuracy=r["accuracy"],final_p95=r["final_p95_ms"]/1000 if r["final_p95_ms"] is not None else None,
                correct_verified_goodput=r["deadline"]["correct_completion_goodput"],
                deadline_pass=r["deadline"]["n"]/r["offered"],verified=r["verified"],
                offered=r["offered"],eligible=r["eligible"],source=r["path"],
                deadline_s=result.get("deadline_s"),offered_qps=result.get("offered_qps"),
                gpu_count=len(result.get("physical_gpus",[])) or None))
    if not rows:return
    panels=list(dict.fromkeys(r["panel"] for r in rows))
    f,axes=plt.subplots(len(panels),4,squeeze=False,figsize=(13.5,3.5*len(panels)),layout="constrained")
    for i,panel in enumerate(panels):
        vals=[r for r in rows if r["panel"]==panel]
        for j,(key,title) in enumerate((("final_p95","Final p95 (s)"),("correct_verified_goodput","Correct verified/s"),
                                        ("deadline_pass","Verified by deadline"),("accuracy","Final accuracy"))):
            ax=axes[i,j]
            ax.set(title=title,xticks=range(4),
                   xticklabels=["A\nAgg\nOrig","B\nAgg\nReduced","C\nHybrid\nOrig","D\nHybrid\nReduced"])
            ax.tick_params(axis="x",labelsize=8)
            for n,x in enumerate(vals):
                if x[key] is not None:
                    ax.bar(n,x[key],color=C["PD"] if x["policy"]=="Original" else C["V"],
                           hatch=None if x["eligible"] else "//")
            if j>=2:
                ax.set(ylim=(0,1.05))
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if j==2:
                ax.axhline(.9,color="#506070",ls="--")
            if j==0:
                metadata=[f'{vals[0]["offered"]} requests']
                if vals[0]["gpu_count"]:
                    metadata.append(f'{vals[0]["gpu_count"]} GPUs at {vals[0]["offered_qps"]:g}/s')
                if vals[0]["deadline_s"]:
                    metadata.append(f'{vals[0]["deadline_s"]} s deadline')
                ax.set_ylabel(vals[0]["panel_name"]+"\n"+" · ".join(metadata),fontsize=8)
    f.suptitle("Verification policy and placement · measured · hatched: failed deadline or warm gate")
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


def computation(out,structural,profiles):
    if not structural:return
    src=json.loads(structural.read_text())
    f,(model,counters)=plt.subplots(1,2,figsize=(10.7,4.2),layout="constrained")
    rows=[]
    styles=dict(P=("#268b69","o"),D=("#0579ae","o"),V_SCORE=("#c45a13","s"),
                V_PREFILL=("#9b42af","s"),V_DECODE=("#9b42af","D"))
    seen=set()
    for model_record in src["arithmetic_intensity"]:
        name=model_record["model"]
        if not any(x in name for x in ("Qwen3-8B","Math-PRM-7B","ThinkPRM-1.5B")):
            continue
        agg={}
        for r in model_record["curves"]:
            if r["min_context"]!=512:continue
            k=r["phase"]
            agg.setdefault(k,[]).append(r)
        for k,values in agg.items():
            values.sort(key=lambda x:x["batch"])
            co,mark=styles[k]
            model.plot([r["batch"] for r in values],[r["modeled_flops_per_byte"] for r in values],
                       "-" if k not in ("D","V_DECODE") else "--",marker=mark,color=co,
                       ms=3,label=k.replace("_"," ").title())
            for r in values:
                rows.append(dict(scope=r["evidence"],model=name,phase=k,batch=r["batch"],context=512,
                    modeled_flops_per_byte=r["modeled_flops_per_byte"],source=str(structural)))
    model.axhline(989.5/3.35,color="#83909e",ls=":",label="Nominal H100 roofline junction")
    model.set(xscale="log",yscale="log",title="Structural arithmetic intensity",
              xlabel="Modeled simultaneous sequences",ylabel="Modeled BF16 FLOP/byte (context 512)")
    model.legend(frameon=False,fontsize=8)
    for p in profiles:
        q=json.loads(p.read_text())
        for d in q["device_characterization"]:
            m=d.get("counters",{})
            x=m.get("dram_bw_pct",{}).get("value_pct")
            y=m.get("sm_busy_pct",{}).get("value_pct")
            if None in (x,y):continue
            phase=d["phase"]
            ok=d["qualified"]
            rows.append(dict(scope="QUALIFIED_GPM_WINDOW" if ok else "DIAGNOSTIC_GPM_WINDOW",
                phase=phase,batch=d["batch"],sm_activity_pct=y,dram_bw_activity_pct=x,
                tensor_activity_pct=m.get("tensor_active_pct",{}).get("value_pct"),source=str(p)))
            label="Qualified" if ok else "Diagnostic"
            co,mark=styles.get(phase,styles["V_DECODE"])
            counters.scatter(x,y,s=65,edgecolor=co,facecolor=co if ok else "white",marker=mark,
                label=label if label not in seen else None)
            counters.annotate(f'{phase.replace("GENERATIVE","GEN")} · {d["batch"]}',(x,y),
                xytext=(3,4),textcoords="offset points",fontsize=8)
            seen.add(label)
    counters.set(title="Measured independent GPU counters",xlabel="NVML DRAM bandwidth activity (%)",
                 ylabel="NVML SM activity (%)",xlim=(0,100),ylim=(0,100))
    if seen: counters.legend(frameon=False)
    else: counters.text(.5,.5,"NOT_MEASURED",transform=counters.transAxes,ha="center")
    write(out,"12_computation_characteristics",f,rows)


def timeline(out,run,root):
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    from .viewer import frame

    x=frame(run,root,None)
    complete=sorted((r for r in x["requests"] if r["status"]=="OK"),
                    key=lambda r:(r["end"]-r["arrive"],r["id"]))
    if not complete:return
    req=complete[len(complete)//2]
    gpus=list(map(int,x["pc"]))
    first=req["arrive"]
    figure,ax=plt.subplots(figsize=(10,3.2),layout="constrained")
    label={}
    rows=[]
    for j,(a,b,g,role,event,rd,branches,critical) in enumerate(req["events"]):
        lo,hi=a-first,b-first
        base=gpus.index(g)
        y=base+.04*((j%5)-2)
        key="V" if role.startswith("V") else role
        ax.broken_barh([(lo,hi-lo)],(y-.085,.17),facecolor=C[key],
                       edgecolor="black" if critical else C[key],linewidth=.5,zorder=3 if critical else 2,
                       alpha=.95 if critical else .30)
        label.setdefault(event,(lo,hi,y,key))
        rows.append(dict(id=req["id"],event=event,gpu=g,phase=role,start=lo,end=hi,round=rd,
                         branch_ids=";".join(branches),on_exposed_chain=critical,source=run["sha256"]))
    parents={e[0]:e[1] for e in req["edges"]}
    def reaches(es,seen):
        res=[]
        for p in es:
            if p in seen:continue
            seen.add(p)
            if p in label:res.append(p)
            else:res.extend(reaches(parents.get(p,()),seen))
        return res
    n=0
    for e,(lo,hi,y,k) in label.items():
        if k=="V":continue
        for parent in reaches(parents.get(e,()),set()):
            _,end,yp,old=label[parent]
            if old!="V":continue
            ax.add_patch(FancyArrowPatch((end,yp),(lo,y),color=C["V"],linestyle=":",
                            arrowstyle="->",mutation_scale=11,alpha=.66,linewidth=.9))
            n+=1
    ax.axvline(req["end"]-first,color=C["Other"],linestyle="--",linewidth=1.)
    ax.set(yticks=range(len(gpus)),yticklabels=[f"GPU {g} · {x['pc'][g]}" for g in gpus],
           ylim=(-.35,len(gpus)-.65),xlabel="Time from request arrival (s) · Host RPC trace",
           title="Observed Native execution of a median-latency request")
    ax.invert_yaxis()
    seen=sorted({k[-1] for k in label.values()})
    handles=[Line2D([0],[0],color=C[k],lw=5,label=k) for k in seen]
    if n: handles.append(Line2D([0],[0],color=C["V"],ls=":",label="V-to-generation dependency"))
    ax.legend(handles=handles,ncols=4,loc="upper center",bbox_to_anchor=(.5,-.22),frameon=False)
    write(out,"10_observed_host_timeline",figure,rows)


def resident_control(out,source):
    data=json.loads(source.read_text())
    rows=[]
    for k in ("pre_4_local","pre_4_split","post_5_local","post_5_split"):
        r=data["runs"][k]
        g=r["active_gpus"]["g"][0]
        v=r["active_gpus"]["v"][0]
        rows.append(dict(generator_gpu=g,verifier_gpu=v,active_placement="Colocated" if g==v else "Split",
            offered=r["offered"],verified=r["verified"],final_p95_s=r["final_ms"]["p95"]/1000,
            correct_30_goodput=r["deadline"]["30"]["correct_completion_goodput"],
            tbt_p99_ms=r["tbt_ms"]["p99"],source=r["sha256"],evidence=data["scope"]))
    f,axes=plt.subplots(1,3,figsize=(11.5,3.3),layout="constrained")
    text=[f'G{r["generator_gpu"]} → V{r["verifier_gpu"]}' for r in rows]
    for ax,(key,xlabel) in zip(axes,(("final_p95_s","Final answer p95 (s)"),
                ("correct_30_goodput","Correct verified/s within 30 s"),("tbt_p99_ms","Internal TBT p99 (ms)")),strict=True):
        ax.barh(range(len(rows)),[r[key] for r in rows],
                 color=[C["PD"] if r["active_placement"]=="Colocated" else C["V"] for r in rows])
        ax.set(yticks=range(len(rows)),yticklabels=text if ax is axes[0] else [],xlabel=xlabel)
        ax.invert_yaxis()
    f.suptitle("Same model residency · one active G and V · measured Native routing control")
    write(out,"13_same_residency_active_placement",f,rows)


def search_crossover(out,beam,bon):
    rows=[]
    for search,source in (("Beam4",beam),("BoN4",bon)):
        data=json.loads(source.read_text())
        for place,x in enumerate(data["paired_trials"],1):
            rows.append(dict(search=search,start=place,requests=x["offered"],
                final_p95_ratio=x["final_p95_ratio"],
                correct_goodput_ratio=x["correct_verified_goodput_ratio"],
                pd_v_verified30=x["deadline"][0]["n"],agg_verified30=x["deadline"][1]["n"],
                pd_v_path=x["paths"][0],agg_path=x["paths"][1],source=str(source),
                evidence="MEASURED_PAIRED_NATIVE_START"))
    f,axes=plt.subplots(1,2,figsize=(9.2,3.1),layout="constrained")
    for ax,k,title in zip(axes,("final_p95_ratio","correct_goodput_ratio"),
                           ("Final p95 · lower is better","Correct verified/s · higher is better"),strict=True):
        for i,(search,color) in enumerate((("Beam4",C["V"]),("BoN4",C["PD"]))):
            v=[x[k] for x in rows if x["search"]==search and x[k] is not None]
            n=len(v)
            ax.scatter(v,[i+(j-(n-1)/2)*.065 for j in range(n)],s=55,color=color,zorder=3)
        ax.axvline(1,ls="--",color=C["Other"],lw=1)
        ax.set(yticks=(0,1),yticklabels=("Beam4 · 3 starts","BoN4 · 1 start"),
               ylim=(1.55,-.55),title=title,xlabel="PD/V ÷ tuned Agg V Pool")
    f.suptitle("Same 2GPU budget and 2.50 req/s · measured paired starts")
    write(out,"14_same_gpu_search_crossover",f,rows)


def independent_quality(out,source):
    data=json.loads(source.read_text())
    names={"cot":"CoT","sc8":"Self-consistency 8","bon8_scoring":"Scoring BoN8","beam8_scoring":"Scoring Beam8"}
    rows=[dict(policy=names[k],correct=r["correct"],offered=r["offered"],accuracy=r["accuracy"],
        final_p95_s=r["final_ms"]["p95"]/1000.,generator_tokens=r["summed_work"]["d_output_tokens"]["mean"],
        v_input_tokens=r["summed_work"]["v_input_tokens"]["mean"],completed30=r["deadline"]["30"]["n"],
        source=r["path"],evidence=data["scope"]) for k,r in data["arms"].items()]
    f,axes=plt.subplots(1,2,figsize=(9.5,3.25),layout="constrained")
    for ax,key,label in zip(axes,("generator_tokens","final_p95_s"),
                            ("Mean generated tokens/request","Final answer p95 (s)"),strict=True):
        if key=="final_p95_s":
            ax.axvline(30,color=C["Other"],ls=":",label="30 s deadline")
            ax.legend(frameon=False,loc="lower right")
        for x in rows:
            beam=x["policy"]=="Scoring Beam8"
            ax.scatter(x[key],x["accuracy"],s=65,marker="D" if beam else "o",
                       color=C["V"] if beam else C["PD"],zorder=3)
            off=(-4,8) if x["policy"].endswith("8") and not beam else (5,6)
            ax.annotate(x["policy"],(x[key],x["accuracy"]),xytext=off,textcoords="offset points",
                        ha="right" if off[0]<0 else "left",fontsize=8)
        ax.set(xlabel=label,ylabel="Final accuracy (256 problems)",ylim=(.53,.73))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    f.suptitle("Independent quality panel · same PD/V deployment · 1.65 req/s")
    write(out,"15_independent_tts_quality_cost",f,rows)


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
    p.add_argument("--roofline",type=Path)
    p.add_argument("--timeline-run")
    p.add_argument("--run-root",type=Path)
    p.add_argument("--resident-control",type=Path)
    p.add_argument("--beam-repeats",type=Path)
    p.add_argument("--bon-reference",type=Path)
    p.add_argument("--physical-quality",type=Path)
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
    queue(a.out,keep(a.queues),a.run_root)
    placements(a.out,keep(a.placement),deadline=30)
    factorial(a.out,a.factorial)
    regimes(a.out,keep(a.placement),set(a.qualified))
    computation(a.out,a.roofline,a.curve)
    if a.timeline_run:
        selected=keep([a.timeline_run])
        if len(selected)!=1 or a.run_root is None:
            p.error("Use one unambiguous observed trace and its actual external run root.")
        timeline(a.out,selected[0],a.run_root)
    if a.resident_control:
        resident_control(a.out,a.resident_control)
    if a.beam_repeats and a.bon_reference:
        search_crossover(a.out,a.beam_repeats,a.bon_reference)
    if a.physical_quality:
        independent_quality(a.out,a.physical_quality)


if __name__=="__main__":
    main()
