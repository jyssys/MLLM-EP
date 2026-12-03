"""Render only the observed datasets and screens. All plots have CSV inputs or exports."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text())


def read_csv(path):
    source=gzip.open if path.suffix==".gz" else open
    with source(path,"rt",newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def save(out,fig,name):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)


def lengths(out, evidence):
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    models=[("Qwen3-8B","a8"),("Qwen3-30B-A3B","a30")]
    lengths,variance,predictors=[],[],[]
    for ax,(model,stem) in zip(axes,models,strict=True):
        data=read(evidence/"a"/f"{stem}_statistics_v2.json")
        for i,prompt in enumerate(sorted(data["rows"],key=lambda r:r["mean"])):
            for tokens in prompt["lengths"]:
                lengths.append(dict(model=model,rank=i,id=prompt["id"],tokens=tokens,capped=tokens==8192))
            ax.scatter([i]*len(prompt["lengths"]),prompt["lengths"],s=10,color="#377eb8",alpha=.55)
        ax.axhline(8192,color="#b23a38",ls=":",lw=1,label="8,192-token cap")
        ax.set(ylabel=model+"\ntokens")
        for key in ("icc_capped","icc_fully_uncensored_prompts"):
            variance.append(dict(model=model,scope=key,**data[key]))
        predictors.extend(dict(model=model,**r) for r in data["prediction"]["metrics"])
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("Prompt rank by observed mean length, separately for each model")
    fig.suptitle("Measured offline sample lengths (8 branches per prompt)")
    save(out,fig,"a_branch_lengths")
    table(out/"a_branch_lengths.csv",lengths)
    fig,ax=plt.subplots(figsize=(8,4))
    for i,row in enumerate(variance):
        ax.bar(i,row["between_variance"],color="#377eb8",label="between prompts" if not i else None)
        ax.bar(i,row["within_variance"],bottom=row["between_variance"],color="#e8903b",
               label="within prompts" if not i else None)
    ax.set_xticks(range(len(variance)),[r["model"]+"\n"+("all; capped" if r["scope"]=="icc_capped" else "uncensored")
                                       for r in variance],fontsize=8)
    ax.set_ylabel("Variance of log(1 + observed tokens)")
    ax.legend()
    save(out,fig,"a_length_variance")
    table(out/"a_length_variance.csv",variance)
    fig,ax=plt.subplots(figsize=(10,4))
    for model,_ in models:
        subset=[r for r in predictors if r["model"]==model]
        ax.plot([r["name"] for r in subset],[r["mae"] for r in subset],marker="o",label=model+" MAE")
        ax.plot([r["name"] for r in subset],[r["p90_abs_error"] for r in subset],ls="--",alpha=.65,
                label=model+" p90 error")
    ax.set_ylabel("Absolute error in remaining capped tokens")
    ax.tick_params(axis="x",rotation=18)
    ax.legend(fontsize=8)
    save(out,fig,"a_remaining_length_predictors")
    table(out/"a_remaining_length_predictors.csv",predictors)


def tts_online(out, evidence, arms, branches):
    panel=[r for r in arms if r["arm"].startswith("main_n8/") and "final95_ms" in r]
    fig,ax=plt.subplots(figsize=(8,4))
    for idx,r in enumerate(panel,1):
        ax.scatter(r["final95_ms"]/1e3,r["joint_req_s"],marker="o" if "agg" in r["arm"] else "s",
                   label=f'{idx}: {r["arm"].split("/")[1]}')
        ax.annotate(str(idx),(r["final95_ms"]/1e3,r["joint_req_s"]),xytext=(4,4),textcoords="offset points")
    ax.set(xlabel="Time to final answer p95 (s)",ylabel="Joint SLO requests/s",
           title="N=8 natural output, single-start online screens")
    ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1,1))
    save(out,fig,"a_online_pareto")
    table(out/"a_online_pareto.csv",panel)
    fig,ax=plt.subplots(figsize=(9,4.5))
    idx=0
    timeline=[]
    for name in ("agg_tp2x2_native","pd_2p2d_spread2","pd_1p3d_spread3"):
        subset=[r for r in branches if r["arm"]=="main_n8/"+name]
        if not subset:
            continue
        prompt=subset[0]["id"]
        for r in (r for r in subset if r["id"]==prompt):
            i=int(r["branch"])
            first,last=(float(r[k])/1000 for k in ("first_ms","last_ms"))
            ax.hlines(idx+i,first,last,color=f"C{idx//8}")
            ax.plot(last,idx+i,"o",color=f"C{idx//8}",ms=3)
            timeline.append({**r,"plot_row":idx+i})
        ax.annotate(name,(.02,idx+6),xycoords=("axes fraction","data"),fontsize=8)
        idx+=8
    ax.set(xlabel="Seconds since scheduled arrival",ylabel="Fixed-seed branch index, stacked by arm",
           title="First held-out request: observed branch completion")
    save(out,fig,"a_branch_completion_timeline")
    table(out/"a_branch_completion_timeline.csv",timeline)
    control=[r for r in arms if r["arm"].startswith("a_context_control") and "final95_ms" in r]
    if not control:
        return
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for pattern in ("agg_dp4","agg_tp2x2","pd_1p3d_concentrated","pd_1p3d_spread3"):
        rows=sorted([r for r in control if r["arm"].split("/")[1].startswith(pattern)],key=lambda r:r["input_mean"])
        x=[r["input_mean"] for r in rows]
        axes[0].plot(x,[r["final95_ms"]/1e3 for r in rows],marker="o",label=pattern)
        nex=[(i,r["connector_bytes"]/2**30) for i,r in zip(x,rows,strict=True) if r["connector_bytes"] is not None]
        if nex:
            axes[1].plot(*zip(*nex),marker="o",label=pattern)
    for ax in axes:
        ax.set_xlabel("Exact input tokens")
        handles,labels=ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles,labels,fontsize=7)
    axes[0].set_ylabel("Time to all samples p95 (s)")
    axes[1].set_ylabel("NIXL-reported bytes / cohort (GiB)")
    fig.suptitle("Measured controlled output, N=8, 128 tokens per branch, 12 prompts")
    save(out,fig,"a_context_crossover")
    table(out/"a_context_crossover.csv",control)


def confirmation(out,evidence):
    path=evidence/"tables"/"control_ratios.json"
    if not path.exists():
        return
    rows=read(path)["pairs"]
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    series=[]
    for ax,key in zip(axes,("final95_ms","tbt99_ms"),strict=True):
        for i,r in enumerate(rows):
            values=r["ratios"][key]
            center=values["geometric_mean"]
            lo,hi=values["ci95"]
            ax.errorbar(center,i,xerr=[[center-lo],[hi-center]],fmt="o",capsize=3)
            series.append(dict(input=r["size"],baseline=r["comparator"],metric=key,ratio=center,lo=lo,hi=hi,
                               absolute_decode_gate=r["absolute_decode_gate"],relative_decode_gate=r["relative_decode_gate"]))
        ax.axvline(1,color=".35",ls="--",lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Spread3 / baseline, "+("final p95" if key=="final95_ms" else "TBT p99"))
    axes[0].set_yticks(range(len(rows)),[r["size"]+" | "+r["comparator"] for r in rows],fontsize=8)
    fig.suptitle("Fixed-output confirmation; paired 95% CI from 3 server starts")
    save(out,fig,"a_context_start_level_ci")
    table(out/"a_context_start_level_ci.csv",series)


def speculative(out,evidence,arms):
    dataset=[
        ("Calibration48","cal_quality.json"),("Calibration span","span_quality_cal.json"),
        ("Heldout48","held_quality.json"),("Validation96","validation96_quality.json"),
        ("Adaptive128","adaptive128_paired_quality.json"),("Large draft cal","big_drafter_cal_quality.json"),
    ]
    rows=[]
    fig,ax=plt.subplots(figsize=(8,5))
    for group,name in dataset:
        if not (evidence/"b"/name).exists():
            continue
        sample=read(evidence/"b"/name)
        rows.extend(dict(group=group,**{k:v for k,v in r.items() if k not in ("task_f1","task_delta","details")})
                    for r in sample)
        ax.scatter([100*(1-r["token_reduction"]) for r in sample],[100*r["f1"] for r in sample],label=group)
    ax.set(xlabel="Target input retained (%)",ylabel="Normalized answer F1 (%)",
           title="Measured natural EOS quality; cohorts not pooled")
    ax.legend(fontsize=8)
    save(out,fig,"b_keep_vs_quality")
    table(out/"b_keep_vs_quality.csv",rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    latency=[]
    for ax,cohort in zip(axes,("position_control","adaptive_position_control"),strict=True):
        for mode in ("full","compact","positional"):
            path=evidence/"b"/cohort/(mode+".json.gz")
            if not path.exists():
                continue
            with gzip.open(path,"rt") as stream:
                measured=json.load(stream)["rows"]
            x=[r["input_tokens"] for r in measured]
            y=[r["prefill_enclosure_ms"] for r in measured]
            ax.scatter(x,y,label=mode,alpha=.65,s=13)
            latency.extend(dict(cohort=cohort,mode=mode,id=r["id"],input_tokens=r["input_tokens"],
                                original_input_tokens=r["original_input_tokens"],
                                prefill_enclosure_ms=r["prefill_enclosure_ms"]) for r in measured)
        ax.set(xlabel="Target prefill input tokens",ylabel="CUDA event enclosure (ms)")
        ax.set_title("Held-out 48" if cohort=="position_control" else "Adaptive validation 128")
        ax.legend(fontsize=8)
    fig.suptitle("Isolated target prefill; SDPA; no draft, queue or KV transfer")
    save(out,fig,"b_target_prefill_timing")
    table(out/"b_target_prefill_timing.csv",latency)
    series=[r for r in arms if r["arm"].startswith("agg_dp2_screen/") or
            r["arm"].startswith(("b/native_pd_fixed","b/pd_prepared"))]
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    variants=(("Native PD",lambda r:r["arm"].startswith("b/native_pd_fixed"),"o"),
              ("Agg DP2",lambda r:"agg_dp2_native" in r["arm"],"o"),
              ("PD prepared Draft30",lambda r:"pd_prepared_q4_draft30" in r["arm"],"^"),
              ("PD prepared Span70",lambda r:"pd_prepared_q4_span70" in r["arm"],"s"),
              ("Agg prepared Draft30",lambda r:"agg_dp2_prepared_draft30" in r["arm"],"^"),
              ("Agg prepared Span70",lambda r:"agg_dp2_prepared_span70" in r["arm"],"s"))
    keys=[("ttft95_ms","TTFT p95 (ms)"),("tpot95_ms","TPOT p95 (ms)"),
          ("tbt99_ms","TBT p99 (ms)"),("joint_tok_s","Joint SLO output tok/s")]
    for ax,(key,label) in zip(axes.flat,keys,strict=True):
        for name,pred,marker in variants:
            part=sorted([r for r in series if pred(r)],key=lambda r:r["qps"])
            ax.plot([r["qps"] for r in part],[r[key] for r in part],marker=marker,label=name,
                    ls="" if "prepared" in name else "-")
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("Realized offered requests/s")
    axes[0,0].legend(fontsize=7)
    fig.suptitle("Online screens, fixed 16-token outputs. Prepared input excludes draft cost.")
    save(out,fig,"b_native_and_prepared_online")
    table(out/"b_native_and_prepared_online.csv",series)
    file=evidence/"b"/"offline_draft_fit.json"
    if file.exists():
        data=read(file)
        subset=[dict(name=k,**v["wall_ms"],reserved_gib=v["max_reserved_gib"]) for k,v in data["costs"].items()]
        fig,ax=plt.subplots(figsize=(8,4))
        ax.bar([x["name"] for x in subset],[x["p95"] for x in subset],color="#377eb8",label="p95")
        ax.scatter([x["name"] for x in subset],[x["p50"] for x in subset],color="#d97521",label="p50")
        ax.set(ylabel="Isolated draft wall time (ms)",title="Measured drafter cost, not hidden or free")
        ax.tick_params(axis="x",rotation=13)
        ax.legend()
        save(out,fig,"b_draft_cost")
        table(out/"b_draft_cost.csv",subset)


def timeline(out,evidence):
    source=evidence/"b"/"profile_q4_intervals.csv.gz"
    if not source.is_file():
        return
    ranges=read_csv(source)
    width=20.0
    states=("P_KERNEL","D_KERNEL","D_QUIET","D_CLIENT_ENCLOSURE")
    length=max(float(r["end_ms"]) for r in ranges)
    boxes={k:[0.0]*(1+int(length//width)) for k in states}
    for row in ranges:
        state=row["state"]
        if state not in boxes:
            continue
        lo,hi=(float(row[k]) for k in ("start_ms","end_ms"))
        for i in range(int(lo//width),int(hi//width)+1):
            boxes[state][i]+=max(0,min((i+1)*width,hi)-max(lo,i*width))
    fig,axes=plt.subplots(4,1,figsize=(11,5),sharex=True)
    saved=[]
    for ax,state in zip(axes,states,strict=True):
        ys=[max(0,min(1,ms/width)) for ms in boxes[state]]
        x=[i*width/1000 for i in range(len(ys))]
        ax.fill_between(x,0,ys,step="post",alpha=.7)
        ax.set(ylabel=state.replace("_","\n"),ylim=(0,1))
        saved.extend(dict(state=state,start_s=t,bin_ms=width,fraction=y) for t,y in zip(x,ys,strict=True))
    axes[-1].set_xlabel("Seconds since replay ROI start")
    fig.suptitle("Diagnostic CUDA trace. TTFT observer gate failed. No drafter inserted.")
    save(out,fig,"b_pd_timeline_diagnostic")
    table(out/"b_pd_timeline_diagnostic.csv",saved)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    arms=read(a.evidence/"tables"/"online_arms.json")
    lengths(a.out,a.evidence)
    tts_online(a.out,a.evidence,arms,read_csv(a.evidence/"tables"/"online_branches.csv"))
    confirmation(a.out,a.evidence)
    speculative(a.out,a.evidence,arms)
    timeline(a.out,a.evidence)


if __name__=="__main__":
    main()
