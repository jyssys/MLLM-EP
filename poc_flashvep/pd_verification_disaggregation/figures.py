"""Regenerate figures from the archived CSV and native evidence."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def gz(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def save(fig,root,name):
    fig.tight_layout()
    for suffix in ("png","pdf"):
        fig.savefig(root/f"{name}.{suffix}",dpi=150)
    plt.close(fig)


def select(rows, name):
    return next((r for r in rows if r["file"]==name),None)


def online_a(a,root,out):
    screen=[r for r in a if ("/matrix3_screen/" in r["file"] or "/matrix2_screen_b/" in r["file"]
                            or r["file"].startswith("pdv/pd_v_prm4096/bon4_q"))
            and r["algorithm"]=="bon" and r["overlap"]=="False" and int(r["completed"])>0]
    for budget in ("2","3"):
        rows=[r for r in screen if r["gpu_budget"]==budget]
        groups=sorted({r["layout"] for r in rows})
        if not groups:
            continue
        colors=plt.get_cmap("tab10")
        fig,axes=plt.subplots(1,3,figsize=(12,3.6))
        for i,group in enumerate(groups):
            items=sorted((r for r in rows if r["layout"]==group),key=lambda r:float(r["offered_qps"]))
            for ax,(field,label,scale) in zip(axes,(
                ("final_p95_ms","Final answer p95 (s)",.001),
                ("tbt_p99_ms","Client TBT p99 (ms)",1),
                ("verified_goodput","Verified goodput (answers/s)",1)),strict=True):
                ax.plot([float(r["offered_qps"]) for r in items],
                        [float(r[field])*scale for r in items],marker="o",label=group,color=colors(i))
                ax.set(xlabel="Realized offered QPS",ylabel=label)
        axes[-1].legend(fontsize=8)
        fig.suptitle(f"Native PDV, {budget} GPUs • Online screening, N32/start")
        save(fig,out,f"a{budget}_placement")
    confirmed=[r for r in a if "/confirm3/" in r["file"] and int(r["completed"])>0]
    if confirmed:
        groups=sorted({r["layout"] for r in confirmed})
        fig,axes=plt.subplots(1,3,figsize=(11,3.7))
        for j,g in enumerate(groups):
            r=[k for k in confirmed if k["layout"]==g]
            for ax,key,y,scale in zip(axes,("final_p95_ms","verified_goodput","decode_pass"),
                ("Final answer p95 (s)","Verified answers/s","Decode SLO pass (%)"),
                (.001,1.,100./float(r[0]["offered"])),strict=True):
                ax.scatter([j]*len(r),[float(x[key])*scale for x in r])
                ax.set(xticks=range(len(groups)),xticklabels=groups,ylabel=y)
        fig.suptitle("Native placement, held-out traces • One point per server start")
        save(fig,out,"a3_held_start_points")
        fig,ax=plt.subplots(figsize=(6.5,4))
        for g in groups:
            rows=[r for r in confirmed if r["layout"]==g]
            ax.scatter([float(r["final_p95_ms"])/1000 for r in rows],
                       [float(r["accuracy"])*100 for r in rows],
                       s=[65+80*float(r["verified_goodput"]) for r in rows],label=g)
        ax.set(xlabel="Final answer p95 (s)",ylabel="Canonical answer accuracy (%)",
               title="Held128 quality and latency • Point area scales with verified goodput")
        ax.legend()
        save(fig,out,"a3_quality_latency_efficiency")
    timeline=[]
    for file in ("pdv/matrix2_screen_b/p_dv/bon4_high.json.gz",
                 "pdv/matrix3_screen/dedicated/bon4_high.json.gz",
                 "pdv/matrix3_screen/dedicated/bon4_over_high.json.gz"):
        if (root/file).is_file():
            data=gz(root/file)
            complete=sorted((r for r in data["rows"] if r["status"]=="OK"),key=lambda r:r["final_ms"])
            if complete:
                timeline.append((file.split("/")[-2:],
                                 next((r for r in complete if r["id"]==complete[len(complete)//2]["id"]),None)))
    if timeline:
        fig,axes=plt.subplots(len(timeline),1,figsize=(10,1.8*len(timeline)),squeeze=False)
        for ax,(name,r) in zip(axes[:,0],timeline,strict=True):
            start=r["scheduled"]
            for ev in r["generations"]:
                if "p_ready" in ev:
                    ax.broken_barh([((ev["p_submit"]-start)*1000,(ev["p_ready"]-ev["p_submit"])*1000)],
                                   (2.65,.5),facecolor="#385a94")
                for g in ev["emissions"]:
                    ax.broken_barh([((g["d_submit"]-start)*1000,(g["d_ready"]-g["d_submit"])*1000)],
                                   (1.65,.5),facecolor="#438a64",alpha=.6)
            for ev in r["verifications"]:
                if "v_ready" in ev:
                    ax.broken_barh([((ev["v_submit"]-start)*1000,(ev["v_ready"]-ev["v_submit"])*1000)],
                                   (.65,.5),facecolor="#a76354",alpha=.6)
            ax.axvline(r["final_ms"],ls=":",color="grey")
            ax.set(yticks=[1,2,3],yticklabels=["V HTTP","D HTTP","P HTTP"],
                   xlabel="Client monotonic time from arrival (ms)",title=" / ".join(name)+" • "+r["id"])
        save(fig,out,"a2_a3_host_phase_timelines")
    path=root/"pdv/pd_v_prm4096/v_probe.json"
    if path.is_file():
        v=json.loads(path.read_text())
        batch=defaultdict(list)
        for r in v["batch_calls"]:
            batch[r["regime"],r["batch"]].append((r["v_ready"]-r["v_submit"])*1000)
        fig,axes=plt.subplots(1,2,figsize=(9,3.3))
        for regime in sorted({k[0] for k in batch}):
            x=sorted(k[1] for k in batch if k[0]==regime)
            y=[np.percentile(batch[regime,k],95) for k in x]
            axes[0].plot(x,y,"o-",label=regime)
            axes[1].plot(x,[1000*k/yv for k,yv in zip(x,y,strict=True)],"o-",label=regime)
        for ax,label in zip(axes,("V HTTP p95 (ms)","Batch size / p95 (sequences/s)"),strict=True):
            ax.set(xlabel="Sequences per explicit API batch",ylabel=label)
            ax.legend()
        fig.suptitle("Native V batch probe on previously generated continuations • Diagnostic")
        save(fig,out,"a_v_batch_latency")
        inc=v["incremental_semantics"]
        if inc:
            fig,ax=plt.subplots(figsize=(6,3.4))
            ax.scatter([x["literal_common_prefix"] for x in inc],
                       [x["prefix_score_max_abs_error"] for x in inc])
            ax.set(xlabel="Identical leading verifier tokens",
                   ylabel="Maximum absolute change to prior step scores",
                   title="Causal verifier score stability • Native diagnostic")
            save(fig,out,"a_v_append_score_stability")
    files={"Best-of-4":"bon4_q1.4.json.gz","Beam":"beam2x2_finalize_q0.85.json.gz",
           "Revision":"revision_q0.85.json.gz"}
    fig,ax=plt.subplots(figsize=(7.,3.6))
    for name,file in files.items():
        path=root/"pdv/pd_v_prm4096"/file
        if path.is_file():
            rows=gz(path)["rows"]
            ratios=np.sort([100*r["feedback_wait_ms"]/r["final_ms"] for r in rows
                            if r["status"]=="OK"])
            if len(ratios):
                ax.step(ratios,np.arange(1,len(ratios)+1)/len(ratios),where="post",label=name)
    if ax.lines:
        ax.set(xlabel="Host feedback wait / final answer time (%)",ylabel="Empirical CDF",
               title="Observed blocking time • Distinct search workloads")
        ax.legend()
        save(fig,out,"a_feedback_wait_fraction")
    else:
        plt.close(fig)


def online_c(c,root,out):
    legacy=[r for r in c if "/sglang_jump_clean128/" in r["file"] and int(r["completed"])]
    if legacy:
        fig,axes=plt.subplots(1,3,figsize=(11,3.6))
        modes=["off","on","overlap"]
        for ix,mode in enumerate(modes):
            selected=[r for r in legacy if r["file"].split("/")[-2].endswith("-"+mode)]
            for ax,key,lab,scale in zip(axes,("final_p95_ms","free_tbt_p99_ms","schema_pass"),
                    ("Final answer p95 (s)","Free-form TBT p99 (ms)","Schema-valid / 64"),
                    (.001,1,1),strict=True):
                jitter=np.linspace(-.075,.075,len(selected)) if len(selected)>1 else [0.]*len(selected)
                ax.scatter([ix+x for x in jitter],[float(r[key])*scale for r in selected])
                ax.set(xticks=range(3),xticklabels=modes,ylabel=lab)
        axes[2].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        fig.suptitle("Historical SGLang Native Jump-forward • One point per server start")
        save(fig,out,"c_legacy_jump_forward")
    diag=root/"grammar/sglang_jump_diag32_numeric/s0-on/scheduler.json"
    if diag.is_file():
        trace=json.loads(diag.read_text())
        events=trace["forward_events"]
        if events:
            first=min(x["clock"] for x in events)
            fig,axes=plt.subplots(1,2,figsize=(10,3.5))
            for q in ("EXTEND","DECODE"):
                t=[x["clock"]-first for x in events if x["mode"]==q]
                axes[0].scatter(t,[q]*len(t),s=6,alpha=.45)
            axes[0].scatter([r["clock"]-first for r in trace["append_batches"]],
                            ["Jump re-entry"]*len(trace["append_batches"]),s=6,alpha=.45)
            axes[0].set(xlabel="Scheduler clock (s)",ylabel="Issued operation")
            a=np.sort([x["net_tokens"] for x in trace["completed_jumps"]])
            b=np.sort([x["input_rows"] for x in trace["append_batches"]])
            for label,values in (("Net token growth",a),("Extend input rows",b)):
                if len(values):
                    axes[1].step(values,np.arange(1,len(values)+1)/len(values),where="post",label=label)
            axes[1].set(xlabel="Tokens or input rows",ylabel="Empirical CDF")
            axes[1].legend()
            fig.suptitle("Legacy scheduler event trace • Diagnostic, not kernel timing")
            save(fig,out,"c_legacy_reentry_trace")
    for space in ("mixed128","structured128"):
        rows=[r for r in c if space in r["file"] and "/native_" in r["file"]
              and int(r["completed"])>0 and r["algorithm"]=="structured"]
        if not rows:
            continue
        fig,axes=plt.subplots(1,3,figsize=(11,3.5))
        for layout in sorted({r["layout"] for r in rows}):
            subset=sorted((r for r in rows if r["layout"]==layout),key=lambda r:float(r["offered_qps"]))
            for ax,key,label in zip(axes,("ttft_p95_ms","tbt_p99_ms","schema_goodput"),
                                  ("TTFT p95 (ms)","TBT p99 (ms)","Valid + joint-SLO req/s"),strict=True):
                ax.plot([float(r["offered_qps"]) for r in subset],
                        [float(r[key]) for r in subset],"o",label=layout)
                ax.set(xlabel="Realized offered QPS",ylabel=label)
        axes[-1].legend()
        fig.suptitle("Native grammar, "+space+" • Online screens; cohorts retain schema errors")
        save(fig,out,"c_"+space+"_native")
    mixed=[r for r in c if ("/native_repeat" in r["file"] or "mixed128" in r["file"]) and
           r["free_tbt_p99_ms"] and r["runtime"]=="vllm" and r["gpu_budget"]=="2"]
    if mixed:
        fig,axes=plt.subplots(1,2,figsize=(9,3.5))
        g=[("PD/PD","plain"),("PD/PD","structured"),("P/D","plain"),("P/D","structured")]
        for i,(layout,mode) in enumerate(g):
            rows=[r for r in mixed if r["layout"]==layout and r["algorithm"]==mode]
            for ax,metric,label in zip(axes,("free_tbt_p99_ms","free_tpot_p95_ms"),
                  ("Free-form TBT p99 (ms)","Free-form TPOT p95 (ms)"),strict=True):
                ax.scatter([i]*len(rows),[float(r[metric]) for r in rows])
                ax.set(xticks=range(len(g)),xticklabels=["\n".join(pair) for pair in g],ylabel=label)
        fig.suptitle("Mixed native serving • Each point is one server/workload arm")
        save(fig,out,"c_mixed_free_decode")
    paths=[r["file"] for r in c if r["file"].endswith("structured128_q5.json.gz")
           and r["layout"]=="PD/PD"]
    if paths:
        rows=gz(root/paths[0])["rows"]
        fig,axes=plt.subplots(1,2,figsize=(9,3.4))
        for name in ("bfcl","jsonschemabench"):
            cohort=[r for r in rows if r["dataset"]==name]
            for ax,values,label in zip(axes,([r["input_tokens"] for r in cohort],
                    [len(r["branches"][0]["token_ids"]) for r in cohort if r["status"]=="OK"]),
                    ("Input tokens (offered)","Output tokens (completed)"),strict=True):
                z=np.sort(values)
                ax.step(z,np.arange(1,len(z)+1)/len(z),where="post",label=name)
                ax.set(xlabel=label,ylabel="Empirical CDF",xscale="log")
                ax.legend()
        save(fig,out,"c_native_length_distribution")
    censuses=sorted((root/"grammar").rglob("census*.json"))
    if censuses:
        fig,axes=plt.subplots(1,2,figsize=(9,3.4))
        for p in censuses:
            if "128" not in p.name:
                continue
            result=json.loads(p.read_text())
            rows=[r for r in result["rows"] if r.get("full_token_replay")]
            groups=defaultdict(list)
            for r in rows:
                groups[r["dataset"]].append(r)
            for k,group in groups.items():
                frac=np.sort([sum(c==1 for c in r["counts"])/r["output_tokens"]
                              for r in group if r.get("output_tokens")])
                run=np.sort([n for r in group for n in r["singleton_runs"]])
                for ax,vals,label in zip(axes,(frac,run),("Singleton fraction","Singleton run (tokens)"),strict=True):
                    if len(vals):
                        ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where="post",
                                label=f"{p.parent.name} • {k}")
                        ax.set(xlabel=label,ylabel="Empirical CDF")
        for ax in axes:
            if ax.lines:
                ax.legend(fontsize=7)
        if any(ax.lines for ax in axes):
            fig.suptitle("Replay of accepted native outputs • Not executed jump-forward")
            save(fig,out,"c_deterministic_runs")
        else:
            plt.close(fig)


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("root","tables","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for stage,fn in (("A",online_a),("C",online_c)):
        with (a.tables/f"{stage}_summary.csv").open() as f:
            fn(list(csv.DictReader(f)),a.root,a.out)


if __name__=="__main__":
    main()
