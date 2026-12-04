"""Regenerate scientific figures and their exact plotting CSVs."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf8") as f:
            return json.load(f)
    return json.loads(path.read_text())


def table(folder,name):
    with (folder/f"{name}.csv").open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(folder,name,fig,rows):
    if rows:
        with (folder/f"{name}.csv").open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=sorted({col for row in rows for col in row}),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=170,bbox_inches="tight")
    plt.close(fig)


def architecture(folder):
    fig,ax=plt.subplots(figsize=(9,2.5))
    ax.axis("off")
    nodes=[(.10,.74,"Arrived FIFO"),(.35,.74,"P: exact / recovery"),(.62,.74,"P→D: changed KV"),
           (.89,.74,"D: decode first"),(.35,.23,"D: two-layer quanta"),(.62,.23,"Ready D-local spans")]
    for x,y,label in nodes:
        ax.text(x,y,label,ha="center",va="center",fontsize=10,transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.42",facecolor="#eaf0fb",edgecolor="#5e7293"))
    for x,y,x2,y2 in ((.18,.74,.25,.74),(.46,.74,.53,.74),(.71,.74,.80,.74),
                      (.38,.23,.51,.23),(.62,.34,.43,.61),(.12,.63,.26,.31)):
        ax.annotate("",xy=(x2,y2),xytext=(x,y),xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->",color="#455978"))
    ax.set_title("Architecture only: publish after all layers; never block P for optional state")
    save(folder,"architecture",fig,[dict(x=x,y=y,label=label) for x,y,label in nodes])


def timeline(folder,evidence):
    candidates=sorted(evidence.glob("online_strict_cal_*/asym.json.gz"))
    f=next((p for p in candidates if any(e["event"]=="resume" for e in read(p)["timeline"])),
           evidence/"online_asym_reduced_natural/asym.json.gz")
    if not f.exists():
        return
    v=read(f)
    pivots=[e["t"] for e in v["timeline"] if e["event"]=="resume"]
    center=next(iter(pivots),v["origin_ms"]+1500)
    lo,hi=center-1250,center+2000
    decode={e["id"]:e["t"] for e in v["timeline"] if e["event"]=="decode_start"}
    seg=[]
    for r in v["records"]:
        for role,beg,end in (("P prefill/recovery",r["p_start"],r["p_end"]),("D decode",decode[r["id"]],r["d_end"]),
                             *[("D optional",q["start"],q["end"]) for q in r["quanta"]]):
            if beg<hi and end>lo:
                seg.append(dict(role=role,id=r["id"],t0_ms=beg-v["origin_ms"],t1_ms=end-v["origin_ms"],
                                visible0_ms=max(beg,lo)-v["origin_ms"],visible1_ms=min(end,hi)-v["origin_ms"]))
    roles=["D optional","D decode","P prefill/recovery"]
    fig,ax=plt.subplots(figsize=(10,3.3))
    labels=sorted({r["id"] for r in seg})
    color={name:plt.get_cmap("tab20")(i%20) for i,name in enumerate(labels)}
    for r in seg:
        x=r["visible0_ms"]
        width=r["visible1_ms"]-x
        y=roles.index(r["role"])
        ax.barh(y,width,left=x,height=.55,color=color[r["id"]],alpha=.85)
        if width>135:
            ax.text(x+width*.50,y,r["id"],ha="center",va="center",fontsize=6.2)
    for e in v["timeline"]:
        if e["event"] in ("resume","pause") and lo<=e["t"]<=hi:
            x=e["t"]-v["origin_ms"]
            ax.axvline(x,alpha=.45,color="black",linewidth=.7,linestyle="--")
            ax.text(x,2.43,e["event"],rotation=90,ha="left",va="bottom",fontsize=7)
    ax.set_yticks(range(3),roles)
    ax.set_xlabel("Monotonic milliseconds from scheduled arrival origin")
    ax.set_title(f"{f.parent.name}: decode-first resume (host boundaries)")
    save(folder,"online_fifo_timeline",fig,seg)


def quality_figures(folder,tables,evidence):
    allq=table(tables,"quality")
    for name,source,key,point in (
        ("ffn_quality_work",{"c1_ffn_core","c1_held80"},"structural_total_reduction","FFN compute reduction / quality"),
        ("estimator_quality_cost",{"c3_ffn_estimator"},"score_cost_ms","Estimator cost / quality (calibration)"),
        ("partial_quality_work",{"c2_conservative_n32","c2_held80"},"structural_total_reduction","Partial KV and recovery work / quality")):
        rows=[]
        fig,ax=plt.subplots(figsize=(8,4.4))
        for i,r in enumerate(q for q in allq if q["run"] in source):
            r=dict(r)
            r["score_cost_ms"]=float(r["mean_cpu_scorer_ms"])+float(r["mean_draft_ms"])
            x=float(r[key])*(100 if key=="structural_total_reduction" else 1)
            y=float(r["delta"])*100
            error=[[max(0,y-float(r["ci_low"])*100)],[max(0,float(r["ci_high"])*100-y)]]
            ax.errorbar(x,y,yerr=error,fmt="o",markersize=4,alpha=.65,
                        color="#496c97" if "held" in r["run"] else "#ae683d")
            if "held" in r["run"] or "estimator" in r["run"]:
                ax.annotate(r["arm"].replace("skip_","").replace("narrow_","width: "),
                            (x,y),xytext=(5,4+6*(i%2)),textcoords="offset points",fontsize=6)
            rows.append(dict(run=r["run"],arm=r["arm"],x=x,delta_f1_pp=y,
                             ci_low_pp=float(r["ci_low"])*100,ci_high_pp=float(r["ci_high"])*100))
        ax.axhline(-1,linestyle=":",color="#aa3939",label="held-out lower CI gate")
        ax.axhline(0,linestyle="--",color="#b5bcc8")
        if key=="score_cost_ms":
            ax.set_xscale("symlog",linthresh=1)
        ax.set_xlabel("Structural target work reduction (%)" if key.startswith("structural") else "Selection + drafter wall time (ms)")
        ax.set_ylabel("Paired F1 difference (percentage points)")
        ax.set_title(point+" — offline BF16")
        ax.legend(loc="best",fontsize=8)
        save(folder,name,fig,rows)
    control=read(evidence/"c0_fidelity.json.gz")
    case=next(r for r in control["data"] if r["n"]==8192)
    groups=[r for r in case["experiments"] if r["arm"].startswith("span_")]
    rows=[]
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for arm in groups:
        n=arm["arm"]
        for i,r in enumerate(arm["layer"]):
            rows.append(dict(arm=n,layer=i,hidden_rms=r["hidden"],key_rms=r["k"],value_rms=r["v"],
                             final_logit_rms=arm["metrics"]["logit_relative_rms"]))
        ax[0].plot(range(36),[r["k"] for r in arm["layer"]],label=n.removeprefix("span_"))
        ax[1].plot(range(36),[r["hidden"] for r in arm["layer"]],label=n.removeprefix("span_"))
    for a,label in zip(ax,("Key","Final-query hidden"),strict=True):
        a.set_xlabel("Transformer layer")
        a.set_ylabel(f"{label} relative RMS")
        a.legend(fontsize=7)
    fig.suptitle("C0, 8,192 prompt tokens: observed state error, not task accuracy")
    save(folder,"layer_state_recovery",fig,rows)


def serving(folder,tables):
    native=table(tables,"native")
    online=table(tables,"online")
    vars=("ttft_p95_ms","tbt_p99_ms","tpot_p95_ms","joint_output_tok_s")
    titles=("TTFT p95 (ms)","TBT p99 (ms)","TPOT p95 (ms)","Joint output tok/s")
    fig,axes=plt.subplots(2,2,figsize=(9,6.3))
    rows=[]
    for path,label in (("native_pd_screen","vLLM PD"),("native_agg_screen","vLLM Agg DP2")):
        grid=sorted((r for r in native if r["run"]==path and r["arm"].startswith("fixed16")),
                    key=lambda r:float(r["offered_qps"]))
        for ax,key,title in zip(axes.flat,vars,titles,strict=True):
            ax.plot([float(r["offered_qps"]) for r in grid],[float(r[key]) for r in grid],
                    marker="o",label=label)
            ax.set_title(title)
            ax.set_xlabel("Realized offered QPS")
            ax.legend(fontsize=8)
        rows.extend(dict(method=label,offered_qps=r["offered_qps"],**{k:r[k] for k in vars}) for r in grid)
    fig.suptitle("Online vLLM baselines, N64 fixed16; finite-cohort screening")
    fig.tight_layout()
    save(folder,"native_qps",fig,rows)
    fig,axes=plt.subplots(2,2,figsize=(10,6.3))
    labels=[]
    rows=[]
    strict=any(r["run"].startswith("online_strict_cal") for r in online)
    proto_prefix="online_strict_cal" if strict else "online_asym_reduced_natural"
    native_prefix="native_pd_strict_cal" if strict else "native_pd_recheck_natural"
    for r in online:
        if r["run"].startswith(proto_prefix) and r["offered"]=="80":
            suffix=r["run"].removeprefix(proto_prefix).strip("_") or "r1"
            label=f"{r['arm']} {suffix}"
            rows.append(dict(method=label,cohort="prototype",**{k:r[k] for k in vars}))
            labels.append(label)
    for r in native:
        if r["run"].startswith(native_prefix) and r["arm"]=="natural":
            label=f"vLLM PD r{r['run'][-1]}"
            rows.append(dict(method=label,cohort="vLLM",**{k:r[k] for k in vars}))
            labels.append(label)
    for ax,key,title in zip(axes.flat,vars,titles,strict=True):
        colors=["#537ba0" if r["method"].startswith("full") else
                "#a88354" if r["method"].startswith("asym") else "#4c8d7e" for r in rows]
        ax.bar(range(len(rows)),[float(r[key]) for r in rows],color=colors)
        ax.set_xticks(range(len(rows)),labels,rotation=53,ha="right",fontsize=7)
        ax.set_title(title)
    fig.suptitle("Natural EOS, N80 same offered trace: independent starts")
    fig.tight_layout()
    save(folder,"natural_online_comparison",fig,rows)


def work_and_draft(folder,tables,evidence):
    rows=[]
    online=table(tables,"online")
    prefix="online_strict_cal" if any(r["run"].startswith("online_strict_cal") for r in online) else "online_asym_reduced_natural"
    for r in online:
        if r["run"].startswith(prefix) and r["arm"]=="asym":
            rows.append(dict(run=r["run"],p_reduction_pct=100*float(r["p_reduction"]),
                             target_reduction_pct=100*float(r["total_reduction"]),
                             background_used_pct=100*(1-float(r["unused_background_flop"])/float(r["background_flop"] or 1))
                             if float(r["background_flop"]) else 0,
                             host_idle_use_pct=100*float(r["d_host_quiet_use"]),resumes=r["resumes"]))
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for ax,keys in zip(axes,(("p_reduction_pct","target_reduction_pct"),("background_used_pct","host_idle_use_pct")),strict=True):
        for j,key in enumerate(keys):
            ax.bar([i+(j-.5)*.30 for i in range(len(rows))],[r[key] for r in rows],width=.28,label=key)
        ax.set_xticks(range(len(rows)),[r["run"].removeprefix(prefix).strip("_") or "r1" for r in rows])
        ax.set_ylabel("%")
        ax.legend(fontsize=7)
    fig.suptitle("Structural work accounting vs measured D host-quiet coverage")
    fig.tight_layout()
    save(folder,"online_work_and_idle",fig,rows)
    rows=[]
    for path in sorted((evidence/"draft_quantum").glob("layer_look*.json")):
        value=read(path)
        rows.extend(dict(lookahead=value["look"],n=r["n"],base_ms=r["base_ms"],bounded_wall_ms=r["layer_ms"],
                         largest_quantum_ms=r["quantum_ms_max"],keep_jaccard=r["keep_jaccard"]) for r in value["records"])
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for look in sorted({r["lookahead"] for r in rows}):
        subset=[r for r in rows if r["lookahead"]==look]
        for ax,key in zip(axes,("bounded_wall_ms","largest_quantum_ms"),strict=True):
            ax.plot([r["n"] for r in subset],[r[key] for r in subset],marker="o",label=f"{look} lookahead")
            ax.set_xlabel("Prompt tokens")
            ax.set_ylabel(key.replace("_"," "))
            ax.legend()
    axes[1].axhline(12,linestyle="--",color="firebrick",linewidth=1)
    fig.suptitle("Isolated GPU: cost of the resumable 0.6B drafter")
    fig.tight_layout()
    save(folder,"draft_layer_quanta",fig,rows)


def layer_work(folder,evidence):
    matches=sorted(evidence.glob("online_strict_cal_*/asym.json.gz"))
    if not matches:
        return
    value=read(matches[0])
    if value["options"]["group_spans"]!=1:
        raise ValueError("Analytic row counts require the fixed single-span graph.")
    run=matches[0].parent.name
    rows=[]
    n=36
    count=[0]*n
    for r in value["records"]:
        for q in r["quanta"]:
            for layer in range(q["begin_layer"],q["end_layer"]):
                count[layer]+=value["options"]["span"]
    p=sum(r["p_work"]["projection_token_layers"] for r in value["records"])//n
    native=sum(r["input_tokens"] for r in value["records"])
    thin=value["options"]["thin"]
    for i,v in enumerate(count):
        rows.append(dict(run=run,layer=i,p_rows=p,full_p_rows=native,d_span_rows=v,
                         d_full_ffn_rows=v if not thin or (i+1)%thin else 0))
    fig,axes=plt.subplots(2,1,figsize=(9,5.2),sharex=True)
    axes[0].plot(range(n),[r["full_p_rows"] for r in rows],label="Full P")
    axes[0].plot(range(n),[r["p_rows"] for r in rows],label="Measured P query rows")
    axes[0].set_ylabel("P query rows")
    axes[0].legend(loc="best")
    axes[1].bar(range(n),[r["d_span_rows"] for r in rows],alpha=.65,label="D query rows")
    axes[1].bar(range(n),[r["d_full_ffn_rows"] for r in rows],alpha=.85,label="D full-FFN rows")
    axes[1].set_xlabel("Transformer layer")
    axes[1].set_ylabel("D rows")
    axes[1].legend(loc="best")
    fig.suptitle(run+": submitted row geometry, not hardware FLOP counters")
    fig.tight_layout()
    save(folder,"layer_work_geometry",fig,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    architecture(a.out)
    timeline(a.out,a.evidence)
    quality_figures(a.out,a.tables,a.evidence)
    serving(a.out,a.tables)
    work_and_draft(a.out,a.tables,a.evidence)
    layer_work(a.out,a.evidence)


if __name__=="__main__":
    main()
