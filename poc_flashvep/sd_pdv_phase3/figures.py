"""Make advisor figures from explicit measured rows and actual trace excerpts."""

import argparse
from bisect import bisect_left
import csv
from html import escape
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from ..sd_pdv_phase2.activity import intersection_intervals, merge

P, D, V = "#6489D0", "#299C83", "#D99A3B"
OTHER, WAIT, IDLE = "#817B8A", "#B64445", "#DDDDE1"
COLORS = dict(P=P, D=D, V=V, MIX="#AA82BB", D_MIX="#62B6A5", D_INIT="#8CB8AF",
              D_FEATURE="#B3CDC7", SAMPLE=OTHER, UNKNOWN=OTHER)
QUALIFIED = "QUALIFIED_PHYSICAL_PROFILE"


def save(fig, output, name):
    for ext in ("png", "pdf"):
        fig.savefig(output/f"{name}.{ext}", dpi=230 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def empty(ax, message="Not measured"):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def metric_text(row):
    return {
        "draft_model": "Independent Draft", "dflash": "DFlash", "eagle3": "EAGLE3",
    }.get(row["method"], row["method"]) + f' K{row["k"]}'


def title(row):
    sizes={"w1":"16K/128","w3":"4K/256","w4":"1K/512","w6":"Natural EOS","p32_short":"32K/short"}
    return f'{metric_text(row)} · {sizes.get(row["workload"],row["workload"])} · {row["qps"]} req/s'


def visible_window(segments, width=12):
    """Center a compact excerpt on a measured D/V overlap or a stage boundary."""
    roles={}
    for seg in segments:
        roles.setdefault((seg["gpu"],seg["stage"]),[]).append((seg["start_ns"],seg["end_ns"]))
    unions={k:merge([np.asarray(vals,dtype="i8")]) for k,vals in roles.items()}
    both=[(int(left),int(right)) for (d,sd),draft in unions.items() if sd=="D"
          for (v,sv),verify in unions.items() if sv=="V" and d!=v
          for left,right in intersection_intervals(draft,verify)]
    if both:
        l,r=max(both,key=lambda x:x[1]-x[0])
        center=(l+r)/2
    else:
        d=sorted(seg["end_ns"] for seg in segments if seg["stage"]=="D")
        v=sorted(seg["start_ns"] for seg in segments if seg["stage"]=="V")
        edges=[(v[j]-end,end+v[j]) for end in d if (j:=bisect_left(v,end))<len(v)]
        center=min(edges)[1]/2 if edges else (
            min(seg["start_ns"] for seg in segments)+width/2*1e6)
    lo=max(0,center/1e6-width/2)
    return lo,lo+width


def timeline(config, profiles, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), layout="constrained")
    for ax, spec in zip(axes.ravel(), config, strict=True):
        row = profiles[spec["profile"]]
        snap = row.get("actual_excerpt")
        segments = (snap["segments"] if snap else
                    (row.get("cross_device") or {}).get("short_actual_timeline", []))
        ax.set_title(spec["label"] + "\n" + title(row), loc="left", fontsize=10)
        if not segments:
            empty(ax, "No attributable excerpt")
            continue
        keys = sorted({x["gpu"] for x in segments} |
                      {k for k in row["devices"] if k.startswith("GPU-")})
        if spec.get("target_first") in keys:
            keys.remove(spec["target_first"])
            keys.insert(0, spec["target_first"])
        default=(0,snap["duration_ns"]/1e6) if snap and snap["duration_ns"]<=20_000_000 else visible_window(segments)
        left, last = spec.get("start_ms",default[0]), spec.get("end_ms",default[1])
        for i, key in enumerate(keys):
            ax.broken_barh([(left, last-left)], (i-.32,.64), facecolors=IDLE, linewidth=0)
        shapes = {}
        for x in segments:
            a = max(x["start_ns"]/1e6, left)
            b = min(x["end_ns"]/1e6, last)
            if b > a:
                shapes.setdefault((keys.index(x["gpu"]), x["stage"]), []).append((a,b-a))
        for (i, stage), rectangles in shapes.items():
            ax.broken_barh(rectangles, (i-.32,.64),
                           facecolors=COLORS.get(stage, OTHER), linewidth=0, rasterized=False)
        ax.set(xlim=(left,last), yticks=range(len(keys)),
               yticklabels=[spec.get("gpu_labels",{}).get(k,k[:12]) for k in keys],
               xlabel="Relative excerpt time (ms)", ylabel="Physical GPU")
        ax.invert_yaxis()
    fig.suptitle("Figure 1. Physical separation and kernel-level overlap")
    fig.legend(handles=[patches.Patch(color=color, label=label) for color,label in
                       ((P,"Prefill"),(D,"Draft"),(V,"Verify"),(OTHER,"Other"),
                        (IDLE,"No recorded kernel"))], loc="outside lower center", ncols=5)
    save(fig, output, "fig1_actual_kernel_timelines")
    timeline_html(config, profiles, output/"device_timeline.html")


def timeline_html(config, profiles, path):
    panels=[]
    for spec in config:
        row=profiles[spec["profile"]]
        snap=row.get("actual_excerpt")
        segments=(snap["segments"] if snap else
                  (row.get("cross_device") or {}).get("short_actual_timeline",[]))
        if not segments:
            continue
        default=(0,snap["duration_ns"]/1e6) if snap and snap["duration_ns"]<=20_000_000 else visible_window(segments)
        left,right=spec.get("start_ms",default[0]),spec.get("end_ms",default[1])
        labels=sorted({s["gpu"] for s in segments} |
                      {k for k in row["devices"] if k.startswith("GPU-")})
        if spec.get("target_first") in labels:
            labels.remove(spec["target_first"])
            labels.insert(0,spec["target_first"])
        pixels=1700
        shapes=[]
        for label in labels:
            i=labels.index(label)
            y=35+36*i
            device=escape(spec.get("gpu_labels",{}).get(label,label[:12]))
            shapes.append(f'<text x="5" y="{y+16}" font-size="14">{device}</text>')
            shapes.append(f'<rect x="108" y="{y}" width="{pixels}" height="23" fill="{IDLE}"/>')
        for i in range(5):
            x=108+pixels*i/4
            shapes.append(f'<text x="{x}" y="14" text-anchor="middle" font-size="13">'
                          f'{left+(right-left)*i/4:.2f} ms</text>')
        for seg in segments:
            start=max(left,seg["start_ns"]/1e6)
            stop=min(right,seg["end_ns"]/1e6)
            if stop<=start:
                continue
            stage=seg["stage"]
            x=108+pixels*(start-left)/(right-left)
            w=pixels*(stop-start)/(right-left)
            y=35+36*labels.index(seg["gpu"])
            ids=seg.get("requests",[])
            reqs=escape(", ".join(ids[:8]))+(" …" if len(ids)>8 else "")
            text=(f'{escape(stage)} · batch marker {seg["range_id"]} · '
                  f'{start:.5f}–{stop:.5f} ms · {reqs}')
            color=COLORS.get(stage,OTHER)
            shapes.append(f'<rect class="stage-{escape(stage.replace("_","-"))}" x="{x:.3f}" y="{y}" '
                          f'width="{w:.4f}" height="23" fill="{color}"><title>{text}</title></rect>')
        panels.append(f'<section><h2>{escape(spec["label"])}</h2><p>{escape(title(row))}</p>'
                      f'<div class="scroll"><svg viewBox="0 0 1840 {45+36*len(labels)}">'
                      f'{"".join(shapes)}</svg></div></section>')
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>SD-PDV actual GPU traces</title>'
        '<style>body{margin:24px;font:16px system-ui;color:#223049} h2{margin-bottom:0}'
        'section p{margin-top:4px}.scroll{overflow-x:auto}svg{min-width:900px;width:100%}'
        'label{margin-right:16px}rect:hover{opacity:.55}</style>'
        '<h1>SD-PDV actual GPU kernel excerpts</h1><p>Hover over a kernel interval to inspect its '
        'attributed batch. Gray means no recorded kernel. These selected excerpts show execution '
        'order, not the workload-wide overlap rate.</p>'
        '<label><input type="checkbox" checked onchange="toggle(this,\'P\')">Prefill</label>'
        '<label><input type="checkbox" checked onchange="toggle(this,\'D\')">Draft</label>'
        '<label><input type="checkbox" checked onchange="toggle(this,\'V\')">Verify</label>'
        '<label>Zoom <input type="range" min="1" max="4" step=".1" value="1" '
        'oninput="zoom(this.value)"></label>'
        + "".join(panels)+
        '<script>function toggle(el,s){document.querySelectorAll(".stage-"+s)'
        '.forEach(x=>x.style.visibility=el.checked?"visible":"hidden")} '
        'function zoom(z){document.querySelectorAll("svg").forEach(x=>x.style.width=(z*100)+"%")}'
        '</script></html>',
        encoding="utf-8",
    )


def pipeline(rows, output):
    fig, matrix = plt.subplots(2, 2, figsize=(12, 7.7), layout="constrained")
    axes=matrix.ravel()
    x = np.arange(len(rows))
    keys = ["overlap_window_fraction", "overlap_draft_fraction", "overlap_verify_fraction"]
    for k, label, i, color in zip(keys, ("Window", "Draft active", "Verify active"), range(3), (OTHER,D,V)):
        axes[0].bar(x+(i-1)*.23, [100*r["distinct_request_overlap"][k] for _,r in rows],
                    width=.22, label=label, color=color)
    for i, stage in enumerate(("D","V")):
        ys = [r.get("physical_diagnostics",{}).get("batch_observations",{})
              .get(stage,{}).get("reqs",{}).get("mean",float("nan")) for _,r in rows]
        axes[1].bar(x+(i-.5)*.31, ys, width=.29, color=COLORS[stage], label=stage)
    for i, (role, label, color) in enumerate((
        ("target_uuid","Target active",V), ("draft_uuid","Draft active",D),
        ("both","Neither device has a recorded kernel",IDLE),
    )):
        vals=[r["physical_diagnostics"]["both_devices_no_recorded_kernel_fraction"] if role=="both"
              else r["devices"][r["distinct_request_overlap"][role]]["observed_busy"] for _,r in rows]
        axes[2].bar(x+(i-1)*.23, 100*np.array(vals),width=.22,label=label,color=color)
    values=[r["physical_diagnostics"].get("window_emissions_per_attributed_target_forward")
            for _,r in rows]
    axes[3].bar(x, [float("nan") if v is None else v for v in values],
                color=OTHER,label="Window ratio")
    for j,v in enumerate(values):
        if v is None:
            axes[3].text(j,.04,"Not measured",ha="center",rotation=90,
                         transform=axes[3].get_xaxis_transform(),fontsize=8)
    for ax, ylabel in zip(axes, ("Distinct-request overlap (%)", "Mean requests per pure-stage batch",
                                 "Window share (%)", "Committed tokens per Target forward")):
        ax.set(xticks=x, xticklabels=[n for n,_ in rows], ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=18)
        ax.legend()
    fig.suptitle("Figure 2. Measured overlap and effective batch size")
    save(fig, output, "fig2_overlap_and_batching")


def demands(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(12.7, max(4.5, len(rows)*.35)), layout="constrained")
    for ax, chosen, label in zip(axes,
            ([x for x in rows if x[1]["evidence"]==QUALIFIED],
             [x for x in rows if x[1]["evidence"]!=QUALIFIED]),
            ("Qualified physical profiles", "Diagnostic profiles (not qualified)")):
        ax.set_title(label)
        if not chosen:
            empty(ax, "No capture in this evidence class")
            continue
        y = np.arange(len(chosen))
        base = np.zeros(len(chosen))
        for role in ("P","D","V","Other"):
            sizes = np.array([100*(r["physical_shares"][role] if role!="Other" else
                             (1-sum(r["physical_shares"].values()))) for _,r in chosen])
            ax.barh(y, sizes, left=base, color=COLORS.get(role, OTHER), label=role, height=.6)
            for j,v in enumerate(sizes):
                if v >= 8:
                    ax.text(base[j]+v/2,j,f"{v:.1f}",ha="center",va="center",fontsize=8)
            base += sizes
        ax.set(yticks=y, yticklabels=[n for n,_ in chosen], xlim=(0,100),
               xlabel="Exclusive GPU kernel-active time (%)")
        ax.invert_yaxis()
    fig.suptitle("Figure 3. GPU demand in speculative configurations")
    handles, labels = next(ax.get_legend_handles_labels() for ax in axes if ax.patches)
    fig.legend(handles,labels,loc="outside lower center", ncols=4)
    save(fig, output, "fig3_stage_demand")


FIELDS = [("ttft_ms_p95","TTFT p95 (ms)",1), ("tpot_ms_p95","TPOT p95 (ms/token)",1),
          ("e2e_ms_p95","E2E p95 (s)",1e-3), ("slo_attainment","SLO attainment (%)",100),
          ("goodput","SLO goodput (requests/s)",1)]


def load_series(path, group):
    rows = list(csv.DictReader(path.open()))
    chosen = []
    for name, matches in group.items():
        cohort = [r for r in rows if any(all(str(r.get(k))==str(v) for k,v in terms.items())
                                         for terms in matches)]
        chosen.append((name, cohort))
    return chosen


def bars(rows, output, name, text):
    fig, axes = plt.subplots(1, 5, figsize=(16, max(4.3,len(rows)*.54+1)), layout="constrained")
    y = np.arange(len(rows))
    for i, ((field,label,scale),ax) in enumerate(zip(FIELDS,axes,strict=True)):
        points = [[float(r[field])*scale for r in observations if r.get(field)]
                  for _,observations in rows]
        for j, values in enumerate(points):
            if not values:
                ax.text(.02,j,"Not measured",va="center",transform=ax.get_yaxis_transform(),fontsize=8)
                continue
            center=median(values)
            ax.barh(j,center,color=(P,D,V,OTHER,WAIT)[i],alpha=.72)
            if len(values)>1:
                ax.scatter(values,np.full(len(values),j),color="#263244",s=9,zorder=4)
            ax.annotate(f"{center:.2f}",(center,j),xytext=(2,0),textcoords="offset points",
                        va="center",fontsize=8)
        ax.set_xlabel(label)
        ax.set_yticks(y, [n for n,_ in rows] if i==0 else [""]*len(y))
        ax.invert_yaxis()
        ax.margins(x=.15)
    fig.suptitle(text)
    save(fig, output, name)


def bottleneck(rows, output):
    fig, axes = plt.subplots(1,3,figsize=(15,4.6),layout="constrained")
    y = np.arange(len(rows))
    base = np.zeros(len(rows))
    for role in ("P","D","V","Other"):
        values = np.array([r["stage_exclusive_ns"].get(role,0)/1e9 if role!="Other" else
                          (r["exclusive_gpu_ns"]-sum(r["stage_exclusive_ns"].get(k,0) for
                                                    k in ("P","D","V")))/1e9 for _,r in rows])
        axes[0].barh(y,values,left=base,color=COLORS.get(role,OTHER),label=role)
        base+=values
    axes[0].set(xlabel="Exclusive device-active time (GPU-s)",yticks=y,yticklabels=[n for n,_ in rows])
    axes[0].invert_yaxis()
    axes[0].legend()
    for j,stage in enumerate(("D","V")):
        vals=[r.get("physical_diagnostics",{}).get("batch_observations",{}).get(stage,{})
              .get("host_dispatch_ms",{}).get("p95",float("nan")) for _,r in rows]
        axes[1].barh(y+(j-.5)*.32,vals,height=.3,label=stage,color=COLORS[stage])
    axes[1].set(xlabel="Host stage dispatch p95 (ms, not GPU time)",yticks=y,yticklabels=[n for n,_ in rows])
    axes[1].invert_yaxis()
    axes[1].legend()
    for i,(_,row) in enumerate(rows):
        diag=row.get("physical_diagnostics",{})
        ms=diag.get("peer_copy_union_ns")
        if ms is None:
            axes[2].text(.02,i,"Not captured",va="center",transform=axes[2].get_yaxis_transform(),fontsize=8)
        else:
            axes[2].barh(i,ms/1e6,color=OTHER)
    axes[2].set(xlabel="Peer copy interval union (ms)",yticks=y,yticklabels=[n for n,_ in rows])
    axes[2].invert_yaxis()
    fig.suptitle("Figure 6. Device work and host dispatch are separate measurements")
    save(fig,output,"fig6_bottlenecks")


def sustained(rows, output):
    workloads=sorted({r["workload"] for _,group in rows for r in group})
    if not workloads:
        return
    fig,matrix=plt.subplots(len(workloads),3,figsize=(13,3.9*len(workloads)),
                            squeeze=False,layout="constrained")
    for study,axes in zip(workloads,matrix):
        for ax, (field,ylabel) in zip(axes,[
            ("completed_req_s_during_arrivals","Completion rate during arrivals (requests/s)"),
            ("goodput","SLO goodput including drain (requests/s)"),
            ("unfinished_users_slope_req_s","Client backlog slope (requests/s)")]):
            for i,(name,cohort) in enumerate(rows):
                chosen=[r for r in cohort if r.get(field) and r["workload"]==study]
                if chosen:
                    style=("o","s","D","^","v","p")[i%6]
                    ax.scatter([float(r["qps"]) for r in chosen],[float(r[field]) for r in chosen],
                               marker=style,label=name)
            ax.set(xlabel="Offered load (requests/s)",ylabel=ylabel)
        axes[2].axhline(0,color=IDLE,linewidth=1)
        axes[0].set_title({"w3":"4K/256 · Independent K5","w4":"1K/512 · Independent K8"}.get(study,study))
        axes[0].legend(fontsize=8)
    fig.suptitle("Figure 7. Sustained online serving at measured load points")
    save(fig,output,"fig7_sustained")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--profiles",type=Path,nargs="+",required=True)
    p.add_argument("--online",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    profiles={str(Path(r["source"]).parent.name+"/"+r["layout"]):r for path in a.profiles
              for r in json.loads(path.read_text())["captures"]}
    selected=json.loads(a.selection.read_text())
    def group(field):
        return [(n,profiles[key]) for n,key in selected.get(field,{}).items()]
    if selected.get("timeline"):
        timeline(selected["timeline"],profiles,a.out)
    if group("overlap"):
        pipeline(group("overlap"),a.out)
    if group("demand"):
        demands(group("demand"),a.out)
    for key,name,text in (
        ("main","fig4_online","Figure 4a. Matched two-GPU serving: K5, 4K/256, 4.50 req/s"),
        ("main_w2","fig4b_online_draft_heavy","Figure 4b. Matched two-GPU serving: K8, 1K/512, 5.50 req/s"),
        ("policies","fig5_scheduling","Figure 5. Target scheduling: DFlash K15, natural EOS, 3.60 req/s"),
    ):
        if selected.get(key):
            bars(load_series(a.online,selected[key]),a.out,name,text)
    if group("bottleneck"):
        bottleneck(group("bottleneck"),a.out)
    if selected.get("sustained"):
        sustained(load_series(a.online,selected["sustained"]),a.out)


if __name__=="__main__":
    main()
