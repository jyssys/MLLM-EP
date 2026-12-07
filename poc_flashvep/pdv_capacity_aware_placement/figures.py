"""Make English figures with source tables, keeping prediction and measurement separate."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .demand import qualified
from .placement import from_measurement
from .optimizer import sha, save


PHASE={"p":"#006e95","d":"#32805b","v":"#be5630","pd":"#527f83","host":"#84919d"}
TEMPLATES={"T0":"Aggregate","T1":"PD / V","T2":"P / DV","T3":"PV / D","T4":"Full PDV","CONTROL":"Control"}
COLORS=dict(zip(TEMPLATES,("#1d566c","#159c80","#c08527","#8c68ac","#c4524a","#7492a1"),strict=True))


class Series:
    def __init__(self,out):
        self.out=out
        self.manifest={}

    def publish(self,name,fig,rows,scope,caption):
        if not rows:
            plt.close(fig)
            return
        words=fill(caption,width=max(56,int(fig.get_figwidth()*16)))
        fig.text(.035,.023,words,color="#3b4e59",fontsize=8)
        margin=min(.23,.07+.032*words.count("\n"))
        fig.tight_layout(rect=(.01,margin,.99,.94))
        for suffix in ("png","pdf"):
            fig.savefig(self.out/(name+"."+suffix),dpi=170,facecolor="white",bbox_inches="tight",pad_inches=.11)
        plt.close(fig)
        path=self.out/(name+".csv")
        with path.open("x",newline="") as f:
            keys=list(dict.fromkeys(k for row in rows for k in row))
            write=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
            write.writeheader()
            write.writerows(rows)
        self.manifest[name]=dict(evidence=scope,rows=len(rows),source_table=path.name,table_sha256=sha(path),
                                 caption=caption)


def base(n=1, *, height=4.65,width=None, title):
    size=width or max(5.8,4.1*n)
    fig,axes=plt.subplots(1,n,squeeze=False,figsize=(size,height))
    fig.suptitle(fill(title,width=max(40,int(size*9))),x=.035,ha="left",fontsize=13,fontweight="bold")
    for ax in axes[0]:
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    return fig,axes[0]


def work_curves(series,rows):
    xs=[r for r in rows if r["experiment"].endswith("_intensity_2g") and
        r["case"]=="gen_v" and qualified(r) and r["algorithm"]!="cot"]
    if not xs:
        xs=[r for r in rows if r["experiment"].endswith("_cal_2g_r1") and r["case"]=="gen_v" and
            r["algorithm"] in ("bon","beam") and r["pair"] in ("m1","m3") and r["qps"]<=1.5 and qualified(r)]
    if not xs:
        return
    data=[]
    fields=(("p_input","P input tokens"),("d_tokens","D generated tokens"),
            ("v_candidates","V scored candidates"),("v_input","V input tokens"))
    fig,axs=base(4,title="Search changes the amount of work offered to each stage")
    for ax,(metric,title) in zip(axs,fields,strict=True):
        for pair in ("m1","m3"):
            records=sorted((r for r in xs if r["pair"]==pair),key=lambda r:(r["algorithm"],r["width"],
                                                                         r["verify_every"],r["qps"]))
            labels=[f'{r["algorithm"].upper()} {r["width"]}/g{r["verify_every"]}' for r in records]
            values=[r["per_verified_work"][metric]["mean"] for r in records]
            if not any(v is not None for v in values):
                continue
            ax.scatter(labels,[v if v is not None else np.nan for v in values],label=pair.upper(),s=28)
            data.extend(dict(source=r["path"],sha256=r["sha256"],pair=pair,budget=r["budget"],qps=r["qps"],
                             policy=label,stage_metric=metric,value=v,offered=r["count"],verified=r["verified"])
                        for r,label,v in zip(records,labels,values,strict=True) if v is not None)
        ax.set_title(title)
        ax.set_ylabel("Mean per verified request")
        ax.tick_params(axis="x",labelrotation=70,labelsize=7)
        ax.legend(frameon=False,fontsize=7)
    series.publish("fig01_search_demand",fig,data,"MEASURED_ONLINE",
                   "Gross P context includes repeated prompts. D counts discarded branches. Work counts are not physical GPU-seconds.")


def verifier(series,rows):
    chosen=[]
    for pair in ("m1","m2","m3","m4","m5"):
        cells=[r for r in rows if r["pair"]==pair and r["case"]=="gen_v" and
               r["algorithm"]=="beam" and r["verify_every"] in (1,4) and qualified(r)
               and r["workload"]["critical_path_mean_ms"]]
        if cells:
            chosen.append(min(cells,key=lambda r:(r["qps"],r["path"])))
    if not chosen:
        return
    fig,(left,right)=base(2,title="Scoring and generating a critique exercise different verifier work")
    tags=[r["pair"].upper() for r in chosen]
    bottom=np.zeros(len(tags))
    records=[]
    for p in ("p","d","pd","v","host"):
        work=np.array([r["workload"]["critical_path_mean_ms"].get(p,0.)/1000. for r in chosen])
        if np.any(work):
            left.bar(tags,work,bottom=bottom,label=p.upper(),color=PHASE[p])
            bottom+=work
        records.extend(dict(source=r["path"],pair=r["pair"],qps=r["qps"],phase=p,
                            measured=y,unit="host exposed seconds",offered=r["count"],verified=r["verified"])
                       for r,y in zip(chosen,work,strict=True) if y>0.)
    left.set_ylabel("Mean host critical path (s)")
    left.legend(frameon=False,ncol=3)
    for k,label in (("v_input","V inputs"),("v_critique","Critique output"),
                    ("v_verdict_input","Verdict inputs")):
        y=[r["per_verified_work"][k]["mean"] for r in chosen]
        right.plot(tags,[v if v and v>0 else np.nan for v in y],"o",label=label)
        records.extend(dict(source=r["path"],pair=r["pair"],qps=r["qps"],phase=k,
                            measured=v,unit="tokens / verified request",offered=r["count"],verified=r["verified"])
                       for r,v in zip(chosen,y,strict=True) if v is not None)
    right.set_yscale("log")
    right.set_ylabel("Mean tokens per verified request")
    right.legend(frameon=False)
    series.publish("fig02_verifier_execution",fig,records,"MEASURED_ONLINE / MEASURED_HOST_TRACE",
                   "Native search policies and offered QPS vary across pairs. The exposed host path contains queueing and RPC; it is not GPU demand.")


def verifier_physical(series,root):
    sources={k:root/p for k,p in {
        "7B scoring":"m1_physical_prm_g4/scoring_profile.json",
        "34B scoring":"m5_physical_prm_g7/scoring_profile.json",
        "ThinkPRM-14B":"m4_physical_think_g3/think_kernel_probe.json",
    }.items()}
    if not any(f.is_file() for f in sources.values()):
        return
    fig,(left,right)=base(2,title="Qualified Native verifier kernel time on a single H100")
    data=[]
    for label,path in sources.items():
        if not path.is_file():
            continue
        book=json.loads(path.read_text())
        think=label=="ThinkPRM-14B"
        for role in ("critique","verdict") if think else ("long",):
            plotted=[]
            for group in book["groups"]:
                if group.get("phase",group.get("bucket"))!=role:
                    continue
                width=group["submitted_width"] if think else group["batch"]
                elapsed=group["kernel_union_ms_per_wave"] if think else group["kernel_union_ms"]
                data.append(dict(source=str(path.relative_to(root)),sha256=sha(path),verifier=label,
                    role=role,submitted_width=width,qualified=group["qualified"],
                    observer_p95=group.get("observer",group.get("change"))["p95"],
                    clean_drift_p50=group["clean_drift"]["p50"],p95_kernel_union_ms=elapsed["p95"],
                    waves=group.get("waves"),mean_input_tokens=group.get("mean_input_tokens"),
                    critique_token_cap=book.get("critique_cap")))
                if group["qualified"]:
                    plotted.append((width,elapsed["p95"]))
            if plotted:
                plot=right if think else left
                x,y=zip(*sorted(plotted),strict=True)
                plot.scatter(x,y,label=role.title() if think else label,s=35)
    for ax,title in ((left,"Scoring, long candidates"),(right,"Generative verification")):
        ax.set(title=title,xlabel="Submitted candidates per wave",ylabel="Kernel union p95 per wave (ms)")
        ax.set_xscale("log",base=2)
        ax.set_yscale("log")
        ticks=(1,2,4,8,16,32) if ax is left else (1,2,4)
        ax.set_xticks(ticks,[str(x) for x in ticks])
        if ax.collections:
            ax.legend(frameon=False,fontsize=8)
    series.publish("fig02b_native_verifier_kernel",fig,data,"MEASURED_MICROBENCHMARK / DIAGNOSTIC CSV",
                   "Only Clean/Profile/Clean-qualified points are plotted. Scoring input lengths differ by model and wave. "
                   "ThinkPRM critique is fixed at 512 output tokens. Two waves at width 4; this p95 is descriptive. "
                   "No integrated P/D/V utilization or serving capacity is inferred.")


def horizon(series,rows):
    matched=defaultdict(list)
    for r in rows:
        if (qualified(r) and ("horizon" in r["experiment"] or "sustained" in r["experiment"])
                and ("short" in r["arm"] or "long_reference" in r["arm"])):
            matched[(r["experiment"],r["case"],r["dataset"],r["qps"],r["algorithm"])].append(r)
    # Long arms in the same experiment reuse the exact prefix of the short arm.
    for key in list(matched):
        matched[key]=[r for r in rows if (r["experiment"],r["case"],r["dataset"],r["qps"],r["algorithm"])==key
                      and r["verify_every"]==1 and qualified(r)]
    pairs=[sorted(v,key=lambda r:r["count"]) for v in matched.values()
           if len(set(r["count"] for r in v))>=2 and max(r["count"] for r in v)>=512]
    if not pairs:
        return
    fig,(a,b)=base(2,title="Short and sustained load can rank placements differently")
    data=[]
    for rs in pairs:
        head,tail=rs[0],rs[-1]
        prefix=head.get("arrival_prefix_keys",{}).get(str(head["count"]))
        if (head["final_ms"]["p95"] is None or tail["final_ms"]["p95"] is None or not prefix
                or prefix!=tail.get("arrival_prefix_keys",{}).get(str(head["count"]))):
            continue
        p=from_measurement(head)
        clr=COLORS[p.template]
        a.plot([head["count"],tail["count"]],[head["final_ms"]["p95"]/1000,tail["final_ms"]["p95"]/1000],
               "o-",color=clr,alpha=.65)
        b.scatter(tail["qps"],tail["backlog"]["unsettled_at_final_arrival"],color=clr,alpha=.7)
        for r in (head,tail):
            data.append(dict(source=r["path"],source_a=head["path"],source_b=tail["path"],
                placement=p.key,case=r["case"],pair=r["pair"],count=r["count"],qps=r["qps"],
                p95_seconds=r["final_ms"]["p95"]/1000,outstanding=r["backlog"]["unsettled_at_final_arrival"],
                regime=r["sustained"]["label"],shared_arrival_prefix_hash=prefix))
    a.set_xlabel("Offered requests in cohort")
    a.set_ylabel("Final answer p95 (s), completed answers")
    b.set_xlabel("Offered QPS")
    b.set_ylabel("Outstanding at final arrival (long cohorts)")
    for k,label in TEMPLATES.items():
        if k!="CONTROL":
            a.plot([],[],"o-",color=COLORS[k],label=label)
    a.legend(frameon=False,fontsize=7,ncol=2)
    series.publish("fig04_horizon_reversal",fig,data,"MEASURED_ONLINE",
                   "Same pair, placement, offered QPS, search and source load sequence within each line. A finite drain does not establish stable capacity.")

    direct=[
        r for r in data if r["pair"]=="m3" and r["qps"]==1.75 and r["case"] in ("agg2","gen_v")
        and r["source"].startswith("m3_cal_sustained_2g/")]
    if len(direct)!=4:
        return
    has_edges=all(next(r for r in rows if r["path"]==x["source"]).get("edge_cohorts")
                  for x in direct if x["count"]==512)
    fig,axes=base(3 if has_edges else 2,
                  title="A short-run PD/V latency advantage reverses on the same arrival trace")
    a,b=axes[:2]
    expanded=[]
    for case,style in (("agg2","T0"),("gen_v","T1")):
        chosen=sorted((r for r in direct if r["case"]==case),key=lambda x:x["count"])
        if len(chosen)!=2:
            continue
        a.plot([x["count"] for x in chosen],[x["p95_seconds"] for x in chosen],"o--",
               color=COLORS[style],label=TEMPLATES[style])
        long=next(r for r in rows if r["path"]==chosen[-1]["source"])
        windows=long["sustained"]["interior_windows"]
        if not windows:
            continue
        pending=[windows[0]["unsettled_start"],*(x["unsettled_end"] for x in windows)]
        b.plot(range(len(pending)),pending,"o-",color=COLORS[style],label=TEMPLATES[style])
        expanded.extend(dict(x,sequence="cohort latency",window=None,unsettled=None) for x in chosen)
        expanded.extend(dict(chosen[-1],sequence="long cohort backlog",window=i,unsettled=n)
                        for i,n in enumerate(pending))
        if has_edges:
            edges=[long["edge_cohorts"][k] for k in ("first","last")]
            values=[e["final_ms"]["p95"] for e in edges]
            if all(x is not None for x in values):
                axes[-1].plot(["First 96","Last 96"],[x/1000 for x in values],"o--",color=COLORS[style])
            for k,e in zip(("first","last"),edges,strict=True):
                expanded.append(dict(chosen[-1],sequence="long cohort "+k+" 96",
                    window=None,unsettled=None,p95_seconds=e["final_ms"]["p95"]/1000
                    if e["final_ms"]["p95"] is not None else None,
                    subcohort_verified=e["valid"],subcohort_within60=e["within60"]))
    a.set(xlabel="Offered requests in cohort",ylabel="Final answer p95 (s)",xticks=(96,512))
    b.set(xlabel="Boundary of preregistered arrival window",ylabel="Outstanding requests",xticks=(0,1,2,3))
    if has_edges:
        axes[-1].set(xlabel="Arrival position within the 512-request load",ylabel="Verified-answer p95 (s)")
    a.legend(frameon=False,fontsize=8)
    series.publish("fig04b_m3_matched_reversal",fig,expanded,"MEASURED_ONLINE / CALIBRATION",
                   "Qwen3-14B, 7B scoring PRM, 2 H100s, and 1.75 offered requests/s. Beam width 4, interval 1. The short trace is the exact prefix of the long trace. First and last subsets use different arrival positions. Only marked points were measured. One startup per placement.")


def within_load_reversal(series, rows):
    layouts = {"pdv_pdv_pdv_g1v1": ("Agg DP3", "T0"),
               "pd_pd_v_g1v1": ("2PD/1V", "T1")}
    picked = {r["case"]: r for r in rows if r["experiment"] == "m1_final_sustain_3g_r1"
              and r["case"] in layouts and r["count"] == 1024 and qualified(r)}
    if set(layouts) != set(picked) or len({r["trace_key"] for r in picked.values()}) != 1:
        return
    fig,(a,b) = base(2,title="One measured load reverses the initial hybrid latency advantage")
    table = []
    for key,(label,style) in layouts.items():
        r = picked[key]
        basis = dict(source=r["path"],raw_sha256=r["sha256"],trace=r["trace_key"],layout=label,
                     offered_qps=r["qps"],realized_qps=r["realized_qps"])
        groups = r["backlog"]["arrival_order_quartiles"]
        p95s = [x["final_ms"]["p95"]/1000 for x in groups]
        a.plot(range(1,5),p95s,"o-",color=COLORS[style],label=label)
        for idx,(group,y) in enumerate(zip(groups,p95s,strict=True),1):
            table.append(dict(basis,sequence="arrival quartile",index=idx,offered=group["offered"],
                              final_p95_s=y))
        windows = r["sustained"]["interior_windows"]
        ends = [windows[0]["v_outstanding_start"],*(x["v_outstanding_end"] for x in windows)]
        b.plot(range(len(ends)),ends,"o-",color=COLORS[style],label=label)
        for idx,y in enumerate(ends):
            table.append(dict(basis,sequence="interior window boundary",index=idx,
                              v_rpc_outstanding=y))
    a.set(xlabel="Arrival quartile, 256 requests each",ylabel="Final p95 (s)",xticks=(1,2,3,4))
    b.set(xlabel="Boundary of the three interior windows",ylabel="Outstanding V RPCs",xticks=(0,1,2,3))
    a.legend(frameon=False)
    series.publish("fig04c_core_within_load_reversal",fig,table,"MEASURED_ONLINE / MEASURED_HOST_TRACE",
                   "Same arrival schedule and request sequence on GPUs 0–2, M1 Beam4, 3.70 offered requests/s. "
                   "Quartiles are subgroups of the full 1,024-request load, not separate short trials. "
                   "Outstanding V RPCs include service, queue and transport. One independent start per placement.")


def profiles(series,bundle):
    data=[]
    fig,axs=base(3,title="Native closed-wave rate depends on batch and context")
    profile=bundle["cost"]["profile"]
    for ax,role,unit in zip(axs,"pdv",("Input tokens/s","Output tokens/s","Candidates/s"),strict=True):
        for pair,book in sorted(profile.items()):
            keys=sorted({(x["bucket"],x.get("tp",1)) for x in book["isolated"] if x["role"]==role})
            for k,tp in keys:
                rows=sorted((x for x in book["isolated"] if x["role"]==role and x["bucket"]==k
                             and x.get("tp",1)==tp and x["actual_success"]==x["waves"]),key=lambda x:x["batch"])
                if rows:
                    ax.plot([x["batch"] for x in rows],[x["median_rate"] for x in rows],"o-",
                        label=f"{pair.upper()} {k}"+(f" TP{tp}" if tp>1 else ""),alpha=.65)
                data.extend(dict(pair=pair,role=role,batch=x["batch"],bucket=k,tp=tp,unit=unit,rate=x["median_rate"],
                                 input_tokens=x["mean_input_tokens"],source=x.get("source",book["paths"][0]))
                            for x in rows)
        ax.set_title(role.upper())
        ax.set_xlabel("Submitted batch size")
        ax.set_ylabel(unit)
        ax.legend(frameon=False,fontsize=7)
    series.publish("fig05_batch_capacity",fig,data,"MEASURED_MICROBENCHMARK",
                   "Client-clock throughput per native wave. Submitted batch is not necessarily the engine batch.")
    samples=[]
    fig,axs=base(3,title="Measured joint offered-work envelope under fixed residency")
    for ax,roles in zip(axs,("pd","pv","dv"),strict=True):
        for pair,book in sorted(profile.items()):
            for x in book["joint"]:
                if set(x["shares"])!=set(roles):
                    continue
                a,b=[x["pressure"]*x["shares"][k] for k in roles]
                ax.scatter(a,b,marker="o" if x["passes"] else "x",s=39,alpha=.7,
                           color=PHASE["p"] if pair=="m1" else PHASE["v"])
                samples.append(dict(pair=pair,role_a=roles[0],role_b=roles[1],
                      offered_normalized_a=a,offered_normalized_b=b,passes=x["passes"],
                      observed_completion_a=x["observed_completion_fraction"].get(roles[0]),
                      observed_completion_b=x["observed_completion_fraction"].get(roles[1]),
                      mix=x["mix"],shape=x.get("shape_bucket"),seconds=x["offered_seconds"],
                      source=x.get("source",book["paths"][0])))
        ax.set_xlabel(roles[0].upper()+" offered / isolated")
        ax.set_ylabel(roles[1].upper()+" offered / isolated")
        ax.set_title(roles.upper()+" colocated")
    series.publish("fig07_joint_capacity",fig,samples,"MEASURED_MICROBENCHMARK",
                   "Circle: observed finite-window gate passed. Cross: failed. Blue: M1; orange: M3. No untested region is imputed.")
    if not samples:
        return
    fig,axs=base(2,title="Joint stress reveals the role that misses offered work")
    for ax,pair in zip(axs,("m1","m3"),strict=True):
        table=np.full((3,3),np.nan)
        for i,a in enumerate("pdv"):
            for j,b in enumerate("pdv"):
                if a==b:
                    continue
                cells=[x for x in samples if x["pair"]==pair and {x["role_a"],x["role_b"]}=={a,b}
                       and x["offered_normalized_a"]+x["offered_normalized_b"]>1.2]
                vals=[x["observed_completion_a" if x["role_a"]==a else "observed_completion_b"] for x in cells]
                vals=[v for v in vals if v is not None]
                if vals:
                    table[i,j]=min(vals)
                    ax.text(j,i,f"{100*table[i,j]:.0f}%",va="center",ha="center",fontsize=11)
        ax.imshow(table,vmin=0,vmax=1.15,cmap="RdYlGn")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=list("PDV"),yticklabels=list("PDV"),
               xlabel="Colocated phase",ylabel="Victim phase",title=pair.upper())
        ax.grid(False)
    series.publish("fig06_colocation",fig,samples,"MEASURED_MICROBENCHMARK",
                   "Minimum completion/offered work among tested pressure >1.2 mixtures, not a kernel slowdown or a long-horizon capacity guarantee.")


def engine_iteration_shape(series,rows):
    labels={"agg4":"Agg DP4","hybrid_2g2v":"2PD / 2V","hybrid_3g1v":"3PD / 1V"}
    arms=[r for r in rows if r["experiment"]=="m1_cal_pressure_4g"
          and r["case"] in labels and qualified(r) and r.get("native_iterations")]
    if len(arms)!=len(labels) or len({r["trace_key"] for r in arms})!=1:
        return
    fig,axes=base(2,title="Native live-search iteration shapes change with placement")
    data=[]
    for ax,role,label in zip(axes,("agg","v"),("Pooled generation","Verification"),strict=True):
        for r,color in zip(sorted(arms,key=lambda x:x["case"]),
                           (COLORS["T0"],COLORS["T1"],COLORS["T4"]),strict=True):
            h=r["native_iterations"].get(role)
            if h is None or h["lanes"]!=h["contributing_lanes"]:
                continue
            finite=[x for x in h["cumulative"] if x["upper"] is not None and x["upper"]>0]
            ax.step([x["upper"] for x in finite],[x["fraction"] for x in finite],
                    where="post",label=labels[r["case"]],color=color)
            data.extend(dict(source=r["path"],sha256=r["sha256"],qps=r["qps"],offered=r["count"],
                             role=role,case=r["case"],iterations=h["iterations"],lanes=h["lanes"],**x)
                        for x in h["cumulative"])
        ax.set(title=label,xlabel="Computed prompt + generated tokens per iteration",
               ylabel="Fraction at or below observed bucket",ylim=(0.,1.03))
        ax.set_xscale("log",base=2)
        ticks=(1,8,32,128,512,2048,8192)
        ax.set_xticks(ticks,[f"{x:,}" for x in ticks])
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        if ax.lines:
            ax.legend(frameon=False,fontsize=8)
    series.publish("fig05b_native_iteration_shape",fig,data,"MEASURED_ONLINE / NATIVE_COUNTERS",
                   "M1 Beam4 interval 1, QPS 5.85, 512 offered requests on the same four H100s. Warm-up excluded. "
                   "These are iteration-token counters, not sequence batch size or kernel occupancy. Lines use logged bucket edges.")


def resident_verifier_control(series,rows):
    labels={"both_first":"2 V (pre)","fixed_v6":"GPU 6 only",
            "fixed_v7":"GPU 7 only","both_last":"2 V (post)"}
    arms=[r for r in rows if r["experiment"]=="m1_dev_resident_4g" and r["arm"] in labels and qualified(r)]
    if len(arms)!=len(labels) or {r["arm"] for r in arms}!=set(labels):
        return
    if len({(r["trace_key"],r["startup_epoch"],tuple(r["gpus"])) for r in arms})!=1:
        return
    data=[]
    for r in sorted(arms,key=lambda x:list(labels).index(x["arm"])):
        hist=r["native_iterations"].get("agg",{})
        small=next((v for v in hist.get("cumulative",[]) if v["upper"]==32),None)
        if not small or hist["lanes"]!=hist["contributing_lanes"]:
            return
        deadline=next(d for d in r["deadlines"] if d["deadline_s"]==30)
        data.append(dict(source=r["path"],sha256=r["sha256"],trace=r["trace_key"],
                         arm=r["arm"],label=labels[r["arm"]],active_v=len(r["observed_verifier_workers"]),
                         offered=r["count"],within30=deadline["valid_verified"],
                         final_p95_ms=r["final_ms"]["p95"],qps=r["qps"],stability=r["sustained"]["label"],
                         small_g_iterations=small["count"],g_iterations=hist["iterations"],
                         fraction_small_g_iterations=small["fraction"],
                         mean_g_queue_ms=r["native"]["agg"]["wall_histograms"]["queue"]["mean_ms"],
                         mean_v_queue_ms=r["native"]["v"]["wall_histograms"]["queue"]["mean_ms"]))
    fig,(a,b,c)=base(3,title="Changing active verifier capacity reshapes generator iterations")
    tags=[d["label"] for d in data]
    colors=["#25818b" if d["active_v"]==2 else "#b26842" for d in data]
    a.bar(tags,[d["within30"]/d["offered"] for d in data],color=colors)
    a.axhline(.9,color="#52646a",linestyle="--",lw=.8)
    a.set(ylabel="Verified within 30 s / offered",ylim=(0,1.06))
    b.plot(tags,[d["mean_v_queue_ms"] for d in data],"o-",label="V queue",color=PHASE["v"])
    b.plot(tags,[d["mean_g_queue_ms"] for d in data],"o-",label="G queue",color=PHASE["pd"])
    b.set(ylabel="Mean native queue (ms)",yscale="log")
    b.legend(frameon=False,fontsize=8)
    c.bar(tags,[d["fraction_small_g_iterations"] for d in data],color=colors)
    c.set(ylabel="G iterations with ≤32 computed tokens",ylim=(0,1.02))
    for ax in (a,c):
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
    for ax in (a,b,c):
        ax.tick_params(axis="x",labelsize=8)
    series.publish("fig06b_fixed_residency_v_count",fig,data,"MEASURED_ONLINE / NATIVE_COUNTERS",
                   "The same four H100s keep two G and two V workers resident. Only V routing changes across "
                   "four 512-request arms in one server start. Computed tokens include prompt and output tokens, "
                   "not native sequence count or kernel occupancy.")


def prediction_metrics(series,cells,pick):
    data=[]
    for c in cells:
        result=c["methods"].get(pick,{})
        for name,x in result.get("prediction_checks",{}).items():
            if x:
                data.append(dict(pair=c["pair"],qps=c["qps"],budget=c["budget"],scope=c["scope"],layout=name,
                                 source=c["arms"][name]["path"],**{k:v for k,v in x.items() if k!="demand_error"}))
    if not data:
        return
    panels=(
        ("fig09_capacity_boundary","Estimated capacity and observed finite-window stability",
         "effective_capacity_req_s","qps","Estimated requests/s","Offered QPS"),
        ("fig10_queue_growth","Queue growth prediction and observation",
         "predicted_queue_growth_fraction","measured_queue_growth_fraction",
         "Predicted excess fraction","Observed outstanding growth / arrivals"),
        ("fig15_model_predictions","Native final latency prediction",
         "predicted_p95_ms","observed_p95_ms","Predicted final p95 (ms)","Measured final p95 (ms)"),
        ("fig15b_goodput_predictions","Native deadline completion goodput prediction",
         "predicted_goodput","observed_goodput","Predicted answers/s","Measured answers/s"),
    )
    for name,title,x,y,xl,yl in panels:
        rows=[r for r in data if r[x] is not None and r[y] is not None and
              (name!="fig09_capacity_boundary" or r["capacity_state"] in ("STABLE_OBSERVED","UNSTABLE_OBSERVED"))]
        if not rows:
            continue
        fig,(ax,)=base(title=title)
        for pair in sorted({r["pair"] for r in rows}):
            z=[r for r in rows if r["pair"]==pair]
            if name=="fig09_capacity_boundary":
                color=plt.get_cmap("tab10")(int(pair[1:])-1)
                for state,mark in (("STABLE_OBSERVED","o"),("UNSTABLE_OBSERVED","x")):
                    within=[r for r in z if r["capacity_state"]==state]
                    if within:
                        ax.scatter([r[x] for r in within],[r[y] for r in within],color=color,marker=mark,
                                   label=pair.upper()+" "+state.split("_",1)[0].lower(),alpha=.68)
            else:
                ax.scatter([r[x] for r in z],[r[y] for r in z],label=pair.upper(),alpha=.68)
        bound=[min(r[k] for r in rows for k in (x,y)),max(r[k] for r in rows for k in (x,y))]
        ax.plot(bound,bound,"--",color="#728797")
        ax.set(xlabel=xl,ylabel=yl)
        ax.legend(frameon=False,fontsize=8)
        series.publish(name,fig,rows,"MODELED PREDICTION vs MEASURED_ONLINE",
                       f"{pick}. Only joined, observed arms. The diagonal is a reference; a measured stable window is not a maximum capacity.")
    demand=[]
    for c in cells:
        for layout,vals in c["methods"].get(pick,{}).get("prediction_checks",{}).items():
            if vals:
                demand.extend(dict(pair=c["pair"],layout=layout,source=c["arms"][layout]["path"],
                                   metric=k,**v) for k,v in vals["demand_error"].items())
    if demand:
        fig,axes=base(3,title="Held-out logical work predictions use no future branches")
        for ax,k,label in zip(axes,("p_input","d_tokens","v_candidates"),
                              ("Gross P input tokens","D produced tokens","V candidates"),strict=True):
            use=[r for r in demand if r["metric"]==k]
            ax.scatter([r["predicted"] for r in use],[r["observed"] for r in use],s=13,alpha=.52)
            extent=max((r[f] for r in use for f in ("predicted","observed")),default=1)
            ax.plot([0.,extent],[0.,extent],"--",color="#647b8a")
            ax.set(title=label,xlabel="Predicted per request",ylabel="Observed per verified request")
        series.publish("fig08_demand_prediction",fig,demand,"MODELED PREDICTION vs MEASURED_ONLINE",
                       "Measurements condition on completed verification and can censor work under overload.")


def matched_scaling(series,rows):
    grid=defaultdict(list)
    for r in rows:
        if ("scale_matched" in r["experiment"] and qualified(r) and r["final_ms"]["p95"] is not None):
            grid[r["trace_key"]].append(r)
    sets=[s for s in grid.values() if len({r["budget"] for r in s})>1]
    if not sets:
        return
    picked=max(sets,key=lambda s:len({r["budget"] for r in s}))
    data=[]
    fig,(a,b)=base(2,title="Scaling control with identical offered requests")
    for name,template in TEMPLATES.items():
        vals=[]
        for r in picked:
            p=from_measurement(r)
            if p.template!=name:
                continue
            d=next(x for x in r["service_deadlines"] if x["deadline_s"]==30)
            point=dict(source=r["path"],qps=r["qps"],pair=r["pair"],budget=r["budget"],offered=r["count"],
                       trace=r["trace_key"],template=template,layout=p.key,
                       goodput=d["completion_goodput"],correct_goodput=d["correct_goodput"],
                       final_p95_ms=r["final_ms"]["p95"],deadline_pass=d["verified_or_cot_complete"]/r["count"],
                       gpu_seconds_per_correct=r["duration_s"]*r["budget"]/r["correct"] if r["correct"] else None)
            vals.append(point)
            data.append(point)
        vals.sort(key=lambda r:r["budget"])
        if vals:
            a.scatter([r["budget"] for r in vals],[r["goodput"] for r in vals],label=template,color=COLORS[name])
            b.scatter([r["budget"] for r in vals],[r["final_p95_ms"]/1000 for r in vals],
                      label=template,color=COLORS[name])
    measured=sorted({r["budget"] for r in data})
    a.set(xlabel="Physical GPUs",ylabel="30 s completion goodput (answers/s)",xticks=measured)
    b.set(xlabel="Physical GPUs",ylabel="Final p95 (s)",xticks=measured)
    a.legend(frameon=False,fontsize=8)
    series.publish("fig22b_same_trace_scaling",fig,data,"MEASURED_ONLINE / CONTROL",
                   "The same offered workload is used across GPU budgets. Each marker is measured. Changes across budgets "
                   "measure scaling, not same-budget placement effects.")


def mixed_capacity(series,rows):
    for budget,tag,layouts in (
        (4,"fig23b_search_mix_capacity",{
            "agg4":"Agg DP4","hybrid_2g2v":"2PD/2V","hybrid_3g1v":"3PD/1V","full_1p1d2v":"1P/1D/2V"}),
        (3,"fig23c_search_mix_capacity_3g",{
            "agg3":"Agg DP3","hybrid_2g1v":"2PD/1V","hybrid_1g2v":"1PD/2V","full_1p1d1v":"1P/1D/1V"}),
    ):
        mixed_capacity_panel(series,rows,budget,tag,layouts)


def mixed_capacity_panel(series,rows,budget,tag,layouts):
    modes={"constant":"Constant","bursty":"Bursty"}
    policies={0.:"Beam 4, every step",.5:"50% Beam / 50% BoN4"}
    cells={(r["arrival_kind"],r["settings"]["bon_fraction"],r["case"]):r
           for r in rows if r["experiment"]==f"m1_dev_mixed_{budget}g" and qualified(r)}
    if not all((m,p,k) in cells for m in modes for p in policies for k in layouts):
        return
    if any(len({cells[m,p,k]["arrival_input_key"] for p in policies for k in layouts})!=1 for m in modes):
        return
    scope={(r["qps"],r["count"],tuple(r["gpus"])) for r in cells.values()}
    if len(scope)!=1:
        return
    (qps,count,gpus),=scope
    records=[]
    fig,axes=base(2,title="Search mix changes verifier capacity needs at the same load")
    for ax,(mode,label) in zip(axes,modes.items(),strict=True):
        for i,(share,policy) in enumerate(policies.items()):
            rates=[]
            for k,name in layouts.items():
                r=cells[mode,share,k]
                d=next(x for x in r["deadlines"] if x["deadline_s"]==30)
                rates.append(d["valid_verified"]/r["count"])
                records.append(dict(source=r["path"],sha256=r["sha256"],
                    input_key=r["arrival_input_key"],pair=r["pair"],gpu_budget=r["budget"],layout=name,
                    arrival=mode,offered_qps=r["qps"],realized_qps=r["realized_qps"],
                    policy=policy,requests=r["count"],verified_by30=d["valid_verified"],
                    verified_goodput_by30=d["verified_completion_goodput"],final_p95_ms=r["final_ms"]["p95"],
                    stability=r["sustained"]["label"],
                    mean_v_candidates=r["per_verified_work"]["v_candidates"]["mean"],
                    mean_d_tokens=r["per_verified_work"]["d_tokens"]["mean"],
                    mean_v_queue_ms=r["native"]["v"]["wall_histograms"]["queue"]["mean_ms"],
                    mean_d_queue_ms=r["native"].get("d",{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")))
            ax.bar(np.arange(len(layouts))+(i-.5)*.37,rates,width=.35,label=policy,
                   color=("#b26842","#267f83")[i])
        ax.axhline(.9,color="#555d65",linestyle="--",lw=.8,label="90% deadline coverage")
        ax.set(title=label+" arrivals",xticks=range(len(layouts)),xticklabels=list(layouts.values()),
               ylim=(0.,1.05),ylabel="Verified within 30 s / offered requests")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    keys,labels=axes[0].get_legend_handles_labels()
    fig.legend(keys,labels,frameon=False,fontsize=8,ncol=3,loc="upper center",
               bbox_to_anchor=(.53,.895))
    series.publish(tag,fig,records,"MEASURED_ONLINE / DEVELOPMENT",
                   f"Qwen3-8B + 7B PRM, physical GPUs {','.join(map(str,gpus))}, offered {qps:.2f} requests/s, "
                   f"{count} requests per arm. Four sequential arms within one start per layout. "
                   "Arrivals and questions match within each panel. This is not a quality or sustainable capacity result.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,action="append",required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--evaluation",type=Path)
    p.add_argument("--replay-eval",action="append",default=[],metavar="TOPK:PATH")
    p.add_argument("--seal",type=Path,action="append",default=[])
    p.add_argument("--raw-root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--proposed",default="A6")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    series=Series(a.out)
    unique={}
    for path in a.runs:
        for row in json.loads(path.read_text())["runs"]:
            previous=unique.get(row["path"])
            if previous is not None and previous["sha256"]!=row["sha256"]:
                raise ValueError(f"An indexed Native trace changed between figure inputs: {row['path']}.")
            unique[row["path"]]=row
    rows=list(unique.values())
    bundle=json.loads(a.bundle.read_text())
    work_curves(series,rows)
    verifier(series,rows)
    if a.raw_root:
        verifier_physical(series,a.raw_root)
    horizon(series,rows)
    within_load_reversal(series,rows)
    profiles(series,bundle)
    engine_iteration_shape(series,rows)
    resident_verifier_control(series,rows)
    matched_scaling(series,rows)
    mixed_capacity(series,rows)
    if a.evaluation:
        evaluation=json.loads(a.evaluation.read_text())
        prediction_metrics(series,evaluation["cells"],a.proposed.partition("_R")[0])
        from .figures_results import results
        results(series,rows,evaluation,a.proposed)
    if a.seal or a.raw_root:
        from .figures_decisions import figure
        parsed=[(int(s.split(":",1)[0]),Path(s.split(":",1)[1])) for s in a.replay_eval]
        figure(series,a.seal,parsed,a.raw_root)
    save(a.out/"figure_manifest.json",series.manifest)
    print(f"{len(series.manifest)} figure groups with source tables.")


if __name__=="__main__":
    main()
