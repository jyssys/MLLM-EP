"""Show which candidates were removed, tried, and retained at each replay budget."""

import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from .demand import qualified
from .figures import PHASE, base
from .optimizer import sha
from .replay_audit import audit, short_rows


def figure(series,receipts,evaluations,raw_root=None):
    tables=[]
    decisions={}
    for path in receipts:
        r=json.loads(path.read_text())
        w=r["workload"]
        k=str(r["cell"]["top_k"])
        d=r["decisions"][k]
        focus=d["methods"][str(r["primary_level"])]
        tables.append(dict(receipt=str(path),cohort=r["cell"]["name"],pair=w["pair"],budget=w["budget"],
                           qps=w["qps"],size=w["offered"],**d["counts"],
                           risk_pruned=len(focus["model_pruned"]),shortlist=len(focus["shortlist"]),
                           replay_received=len(r["replay"]["received"]),measured_plan=len(r["decision_scope"])))
        decisions[r["cell"]["name"]]=(path,r)
    if tables:
        fig,axes=base(2,title="A shortlist is not the full measured comparison")
        for field,label in (("enumerated","Enumerated"),("memory_possible","Memory-possible"),
                            ("shortlist","Proposed shortlist"),("measured_plan","Planned comparison")):
            x=sorted({r["budget"] for r in tables})
            lo=[min(r[field] for r in tables if r["budget"]==n) for n in x]
            hi=[max(r[field] for r in tables if r["budget"]==n) for n in x]
            axes[0].plot(x,hi,"o-",label=label)
            axes[0].fill_between(x,lo,hi,alpha=.10)
        axes[0].set(xlabel="Physical GPUs",ylabel="Number of layouts")
        axes[0].legend(frameon=False,fontsize=7)
        axes[1].scatter([r["memory_possible"] for r in tables],[r["replay_received"] for r in tables],alpha=.64)
        axes[1].set(xlabel="Memory-possible layouts",ylabel="Received unique shortened replay runs")
        series.publish("fig12_candidate_reduction",fig,tables,"FROZEN_PLANS / MEASURED_REPLAY",
                       "Candidate counts include actual TP group constraints. The final comparison also runs baseline and oracle anchors.")

    from .evaluate import summarize

    stats=[]
    registered={k:(path,{(c["experiment"],c["trace_key"]):c for c in json.loads(path.read_text())["cells"]
                         if c["cohort"] in decisions and decisions[c["cohort"]][1]["replay"]["requested"]})
                for k,path in evaluations}
    def complete(k,c):
        level=decisions[c["cohort"]][1]["primary_level"]
        candidates=[c["methods"].get(method,{}) for method in (f"A{level}_R{k}","B6_TriInferStyle")]
        return all(r.get("replay_kind")=="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY" and
                   r["online_replays"]==r["replay_candidates_requested"]>0 for r in candidates)
    comparable={k:(path,{key:c for key,c in rows.items() if complete(k,c)})
                for k,(path,rows) in registered.items() if rows}
    common=set.intersection(*(set(rows) for _,rows in comparable.values())) if comparable else set()
    for k,(path,rows) in comparable.items():
        matched=[rows[c] for c in sorted(common)]
        level_ids={decisions[c["cohort"]][1]["primary_level"] for c in matched}
        if len(level_ids)!=1:
            continue
        level=next(iter(level_ids))
        summary=summarize(matched)
        for method,label in ((f"A{level}_R{k}",f"Selected ablation (A{level})"),("B6_TriInferStyle","TriInfer-style")):
            details=summary.get(method)
            if not details or not details["eligible_cells"]:
                continue
            stats.append(dict(source=str(path),replay_budget=k,label=label,method=method,
                              matched_starts=len(matched),
                              matched_cohorts=",".join(sorted({x["cohort"] for x in matched})),**details))
    if stats:
        fig,axes=base(2,title="Restricted regret under matched short-replay budgets")
        for label in sorted({x["label"] for x in stats}):
            y=sorted((x for x in stats if x["label"]==label),key=lambda r:r["replay_budget"])
            for ax,k in zip(axes,("median_regret","p95_regret"),strict=True):
                ax.plot([r["replay_budget"] for r in y],[100*r[k] for r in y],"o-",label=label)
        for ax,label in zip(axes,("Median regret (%)","p95 regret (%)"),strict=True):
            ax.set(xlabel="Maximum short trials per policy",ylabel=label)
            ax.legend(frameon=False,fontsize=7)
        series.publish("fig18_replay_budget",fig,stats,"FROZEN_POLICY / MEASURED_ONLINE",
                       "The same starts appear at every shown budget. Both policies have qualified Native results "
                       "for every requested short trial at every budget. Historical fallback is excluded.")
    if 3 in registered:
        _,rows=registered[3]
        reversal_panel(series,rows.values(),decisions)
    if raw_root:
        physical(series,raw_root)
        device_activity(series,raw_root)
        feedback_residency_panel(series,raw_root)
        feedback_pressure_panel(series,raw_root)
        verifier_pressure_panel(series,raw_root)
        budget_transfer_panel(series,raw_root)
        verifier_burst_panel(series,raw_root)
        verifier_colocation_panel(series,raw_root)
        verifier_load_panel(series,raw_root)
        sampler_bucket_panel(series,raw_root)
        choice_confirmation_panel(series,raw_root)
        objective_crossover_panel(series,raw_root)


def objective_crossover_panel(series,root):
    folder=root/"review/core_m1_g4_confirm"
    paths=[folder/x/"evaluation.json" for x in ("r3","interactive_r3")]
    if not all(p.is_file() for p in paths):
        return
    cells=[json.loads(p.read_text())["cells"] for p in paths]
    if any(len(r)!=1 for r in cells):
        return
    r,i=[row[0] for row in cells]
    if r["trace_key"]!=i["trace_key"] or r["arms"]!=i["arms"]:
        raise ValueError("The two service objectives must use the same Native results.")
    fig,(a,b)=base(2,title="The service objective changes the preferred 3-GPU layout")
    rows=[]
    for k,arm in r["arms"].items():
        nominal,strict=r["layout_truth"][k],i["layout_truth"][k]
        rows.append(dict(source=arm["path"],raw_sha256=arm["sha256"],trace=r["trace_key"],
                         layout=k.split(":")[0].upper(),offered=r["count"],qps=r["qps"],
                         interval=r["verify_every"],reasoning_goodput=nominal["goodput"],
                         reasoning_optimum=k==r["oracle"],decode_pass=strict["decode_pass_rate"],
                         interactive_goodput=strict["goodput"],interactive_optimum=k==i["oracle"],
                         interactive_eligible=strict["eligible"],final_p95_ms=nominal["p95_ms"]))
    for ax,key,highlight in ((a,"reasoning_goodput","reasoning_optimum"),
                             (b,"decode_pass","interactive_optimum")):
        for j,x in enumerate(rows):
            ax.scatter(j,x[key],color="#178e77" if x[highlight] else "#597989",
                       marker="*" if x[highlight] else "o",s=78 if x[highlight] else 32)
        ax.set(xticks=range(len(rows)),xticklabels=[x["layout"] for x in rows])
        ax.tick_params(axis="x",labelrotation=28,labelsize=8)
    a.set(ylabel="30 s completion goodput (answers/s)",title="Reasoning objective")
    b.set(ylabel="Share passing all internal decode limits",title="Legacy Interactive profile")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.axhline(.95,color="#6e7680",lw=1,linestyle="--")
    series.publish("fig19c_service_profile_crossover",fig,rows,"MEASURED_ONLINE / DIFFERENT_SLO",
                   "Same M1 Beam4 requests, verification every four semantic steps, N=128. "
                   "Stars identify the best measured eligible layout for that service objective. "
                   "The Interactive objective also checks TTFT and verified completion.")


def choice_confirmation_panel(series,root):
    path=root/"review/auto_4g_choice_confirmation/paired.json"
    if not path.is_file():
        return
    report=json.loads(path.read_text())
    records=report["records"]
    if not records:
        return
    fig,(a,b)=base(2,title="Preselected 4-GPU layouts under independent sustained loads")
    table=[]
    layouts=(("aggregate","Agg DP4","#255a71"),
             ("primary","2PD/2V","#159c80"),("triinfer","2PV/2D","#a65b37"))
    for i,(role,label,color) in enumerate(layouts):
        for j,r in enumerate(records):
            t=r["status"][role]
            table.append(dict(source=r["sources"][role],paired_receipt=str(path.relative_to(root)),
                start=r["start"],seed=r["seed"],trace=r["trace"],role=role,layout=label,
                offered=1024,deadline_s=30,**t))
            x=j+(i-1)*.19
            shape="o" if t["eligible"] else "x"
            if t["p95_ms"] is not None:
                a.scatter(x,t["p95_ms"]/1000,color=color,s=35,marker=shape,label=label if j==0 else None)
            b.scatter(x,t["pass_rate"],color=color,s=35,marker=shape)
    for ax in (a,b):
        ax.set(xticks=range(len(records)),xticklabels=["R"+r["start"].rsplit("_r",1)[-1] for r in records],
               xlabel="Independent server start")
    a.set_ylabel("Final p95 (s)")
    b.set_ylabel("Verified by 30 s / offered requests")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.axhline(.9,color="#6e7680",lw=1,linestyle="--")
    a.legend(frameon=False,fontsize=8)
    series.publish("fig19b_repeated_frozen_choices",fig,table,"MEASURED_ONLINE / CONFIRMATION",
                   "M1 Beam4, 4.65 offered requests/s and N=1,024 per arm. Arrival seeds differ. "
                   "Crosses did not qualify. These repeats do not add a new restricted-oracle population.")


def sampler_bucket_panel(series,root):
    paths=[root/n/"physical_control.json" for n in
           ("m1_native_sampler_bucket_g3","m1_native_sampler_bucket_g3_wait_retry")]
    path=next((p for p in paths if p.is_file()),None)
    if not path:
        return
    source=json.loads(path.read_text())
    rows=[dict(source=str(path.relative_to(root)),raw_sha256=sha(path),physical_gpu=source["physical_gpu"],
               mode=r["mode"],start_pair=r["start_pair"],batch=s["batch"],split=s["split"],
               measured_ms=s["first_wall_ms"],mask_sha256=s["mask_sha256"],
               median_repeat_ms=np.median(s["repeat_wall_ms"]))
          for r in source["records"] for s in r["rows"]]
    if not rows:
        return
    fig,(a,)=base(title="A new Native sampler bucket pays the cold compilation cost",width=6.7)
    keys=sorted({(r["batch"],r["split"]) for r in rows})
    x=np.arange(len(keys))
    for mode,offset,color,label in (("reference",-.16,"#aa5b40","Warm batch 16 only"),
                                   ("coverage",.16,"#197e78","Warm every shown bucket")):
        for i,(size,split) in enumerate(keys):
            ys=[r["measured_ms"] for r in rows if r["mode"]==mode and r["batch"]==size and r["split"]==split]
            a.scatter([x[i]+offset]*len(ys),ys,marker="o",s=34,color=color,label=label if i==0 else None)
    a.set(yscale="log",ylabel="First synchronized sampler call (ms)",
          xticks=x,xticklabels=[f"Batch {size} / split {split}" for size,split in keys])
    a.legend(frameon=False,fontsize=8)
    series.publish("fig26c_sampler_cold_buckets",fig,rows,source["scope"],
                   "One H100, synthetic logits, and independent caches. Each color has two fresh starts. "
                   "Masks match. Time includes host compilation. This is not a serving result.")


def reversal_panel(series,cells,seals):
    data=[]
    cache={}
    for cell in cells:
        if cell["scope"]!="FINAL_HELD_OUT" or cell["slo"]!="reasoning":
            continue
        name=cell["cohort"]
        path,receipt=seals[name]
        if name not in cache:
            cache[name]=short_rows(path,receipt)
        for row in audit(cell,receipt,cache[name],3):
            if row["choice"]==row["best"] or row["short_goodput_rank_reversal"] is None:
                continue
            if not row["best_short_goodput"] or not row["best_final_goodput"]:
                continue
            data.append(dict(row,short_ratio=row["choice_short_goodput"]/row["best_short_goodput"],
                             final_ratio=row["choice_final_goodput"]/row["best_final_goodput"]))
    if not data:
        return
    fig,(ax,)=base(title="Short replay can reverse the final placement ranking")
    for method in sorted({r["method"] for r in data}):
        rows=[r for r in data if r["method"]==method]
        ax.scatter([r["short_ratio"] for r in rows],[r["final_ratio"] for r in rows],
                   s=42 if method.startswith("A") else 69,
                   alpha=.56,marker="o" if method.startswith("A") else "+",label=method)
    ax.axvline(1,color="#9299a0",ls=":")
    ax.axhline(1,color="#9299a0",ls=":")
    ax.set(xlabel="Short-trial goodput ratio",ylabel="Held-out goodput ratio")
    ax.legend(frameon=False,fontsize=8)
    series.publish("fig18b_short_to_final_rank",fig,data,"MEASURED_ONLINE / MATCHED POLICY",
                   "The ratios compare the selected layout with the final measured best. Both layouts passed warm-up. "
                   "A point right of 1 and below 1 reverses. "
                   "Repeated final starts can share a single short trial. The two stages may differ in prompt and arrival realizations.")


def device_activity(series,root):
    source=root/"m1_dev_long_gpm_3g_early"/"gpm_summary.json"
    if not source.is_file():
        return
    info=json.loads(source.read_text())
    if not info["qualified"] or not all(x["qualified_coverage"] for x in info["devices"].values()):
        return
    fields={"graphics_active_pct":"Graphics active","sm_busy_pct":"SM busy",
            "tensor_active_pct":"Tensor active","dram_bw_pct":"DRAM BW"}
    roles=("p","d","v")
    fig,(ax,)=base(title="Integrated device activity by role: one qualified Native workload",width=8.4)
    table=[]
    for i,role in enumerate(roles):
        obj=info["devices"][role]
        ax.bar(np.arange(len(fields))+(i-1)*.26,[obj[k]["value_pct"] for k in fields],
               width=.23,label=role.upper(),color=PHASE[role])
        for k,label in fields.items():
            table.append(dict(source=str(source.relative_to(root)),sha256=sha(source),role=role,
                uuid=obj["uuid"],offered=info["n"],observed_arrival_span_s=info["interval_s"],
                poll_s=info["period_s"],windows=obj["valid_windows"],metric=label,**obj[k]))
    ax.set(xticks=np.arange(len(fields)),xticklabels=list(fields.values()),ylim=(0.,105.),
           ylabel="Time-weighted device counter (%)")
    ax.legend(frameon=False,ncol=3)
    series.publish("fig05c_native_device_activity",fig,table,"MEASURED_ONLINE / QUALIFIED DEVICE COUNTERS",
                   "M1 Full PDV, Beam4 scored every four steps, offered 2.25 requests/s, 512 requests. "
                   "Clean/Profile/Clean observer guard passed. The counters are sampled on exclusive role GPUs, "
                   "not per-request kernel times or physical idle windows.")


def feedback_residency_panel(series,root):
    sources=sorted((root/"review").glob("m1_resident_feedback_*/host_gates.json"))
    if not sources:
        return
    path=sources[-1]
    data=[dict(r,analysis_source=str(path.relative_to(root))) for r in json.loads(path.read_text())["rows"]
          if r["period"]=="interior"]
    if len(data)!=4:
        return
    names=("2 V (pre)","V6 only","V7 only","2 V (post)")
    colors=["#25818b" if r["active_v"]==2 else "#b26842" for r in data]
    fig,(a,b)=base(2,title="Verifier routing changes per-user blocking")
    a.bar(names,[r["fraction_request_s_in_v_gate_without_own_g"] for r in data],color=colors)
    a.set(ylabel="Share of user request time in V gate",ylim=(0,1))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    x=np.arange(4)
    b.bar(x-.18,[r["average_unsettled"] for r in data],width=.34,color="#78909a",label="All unsettled")
    b.bar(x+.18,[r["average_users_in_v_gate_without_own_g"] for r in data],width=.34,
          color=PHASE["v"],label="Waiting at V gate")
    b.set(xticks=x,xticklabels=names,ylabel="Average simultaneous user requests",
          ylim=(0.,1.20*max(r["average_unsettled"] for r in data)))
    b.legend(frameon=False,fontsize=8)
    series.publish("fig06c_verifier_gate_residency",fig,data,"MEASURED_HOST_TRACE / CONTROL",
                   "Four matched arms in one Native server start. Gate requires a later generation descendant and no "
                   "overlapping own generation. At least one generation stream remained open in every observed window. "
                   "This is not GPU idle or physical service demand.")


def feedback_pressure_panel(series,root):
    sources=sorted((root/"review").glob("m1_pressure_feedback_*/host_gates.json"))
    source=root/"review/m1_pressure_3g_0103/runs.json"
    if not sources or not source.is_file():
        return
    labels={"agg3":"Agg DP3","hybrid_2g1v":"2PD / 1V","hybrid_1g2v":"1PD / 2V"}
    analysis=sources[-1]
    gates=json.loads(analysis.read_text())["rows"]
    native={r["path"]:r for r in json.loads(source.read_text())["runs"]}
    data=[]
    for r in gates:
        n=native[r["source"]]
        if r["sha256"]!=n["sha256"]:
            raise ValueError("Feedback and queue plots require the same native trace.")
        data.append(dict(r,analysis_source=str(analysis.relative_to(root)),
            queue_source=str(source.relative_to(root)),stability=n["sustained"]["label"],
            mean_g_queue_ms=n["native"]["agg"]["wall_histograms"]["queue"]["mean_ms"],
            mean_v_queue_ms=n["native"]["v"]["wall_histograms"]["queue"]["mean_ms"]))
    fig,(a,b)=base(2,title="The same overloaded search can wait on different stages")
    whole=[]
    for case,label in labels.items():
        rows=[r for r in data if r["arm"]==case and r["period"]!="interior"]
        a.plot([int(r["period"]) for r in rows],[r["fraction_request_s_in_v_gate_without_own_g"] for r in rows],
               "o-",label=label)
        whole.extend(r for r in data if r["arm"]==case and r["period"]=="interior")
    a.set(xlabel="Fixed interior window",ylabel="Share of user request time in V gate",xticks=(1,2,3),ylim=(0,1))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,fontsize=8)
    x=np.arange(len(whole))
    for offset,role,label in ((-.18,"g","G queue"),(.18,"v","V queue")):
        b.bar(x+offset,[r[f"mean_{role}_queue_ms"] for r in whole],width=.34,
              color=PHASE["pd" if role=="g" else "v"],label=label)
    b.set(xticks=x,xticklabels=[labels[r["arm"]] for r in whole],yscale="log",ylabel="Mean native queue (ms)")
    b.legend(frameon=False,fontsize=8)
    series.publish("fig10b_feedback_bottleneck_counterexample",fig,data,"MEASURED_HOST_TRACE / MATCHED PLACEMENT",
                   "M1 Beam4 on the same three H100s and offered trace, QPS 4.65, N=512. All shown arms were unstable. "
                   "Left: user-level blocking in the matched arrival windows. Right: Native queue means over each run. "
                   "Replicas differ by placement. Neither panel measures GPU idle.")


def verifier_pressure_panel(series,root):
    source=root/"review/auto_pressure8/runs.json"
    if not source.is_file():
        return
    labels={"agg8":"Agg DP8","hybrid_5g3v":"5PD / 3V",
            "hybrid_6g2v":"6PD / 2V","full_2p4d2v":"2P / 4D / 2V"}
    native={r["case"]:r for r in json.loads(source.read_text())["runs"] if qualified(r)}
    if set(native)!=set(labels) or len({(r["trace_key"],tuple(r["gpus"])) for r in native.values()})!=1:
        return
    fig,(left,right)=base(2,title="Verifier backlog separates 8-GPU placements under sustained arrivals")
    rows=[]
    for idx,(case,label) in enumerate(labels.items()):
        run=native[case]
        windows=run["sustained"]["interior_windows"]
        x=np.arange(len(windows)+1)
        if not windows:
            continue
        verified=[windows[0]["v_outstanding_start"]]+[w["v_outstanding_end"] for w in windows]
        line,=left.plot(x,verified,"o-",label=label)
        d=next(d for d in run["service_deadlines"] if d["deadline_s"]==30)
        value=run["final_ms"]["p95"]/1000
        right.bar(idx,value,color=line.get_color(),alpha=.82)
        right.text(idx,value+.45,f'{d["verified_or_cot_complete"]:,}/{run["count"]:,}',
                   ha="center",fontsize=8)
        for i,n in zip(x,verified,strict=True):
            rows.append(dict(source=run["path"],sha256=run["sha256"],trace=run["trace_key"],case=case,
                             pair=run["pair"],algorithm=run["algorithm"],width=run["width"],
                             verify_every=run["verify_every"],gpus=run["budget"],qps=run["qps"],
                             realized_qps=run["realized_qps"],offered=run["count"],window_edge=i,
                             outstanding_v_groups=n,final_p95_s=value,completed_within_30_s=d["verified_or_cot_complete"],
                             goodput=d["completion_goodput"],observed_stability=run["sustained"]["label"]))
    left.set(xlabel="Fixed interior window boundary",ylabel="Outstanding verifier groups",xticks=(0,1,2,3))
    left.legend(frameon=False,fontsize=8)
    right.set(xticks=range(len(labels)),xticklabels=list(labels.values()),ylabel="Final answer p95 (s)",
              ylim=(0.,max(r["final_p95_s"] for r in rows)*1.17))
    right.tick_params(axis="x",labelrotation=18)
    series.publish("fig10c_verifier_backlog_8g",fig,rows,"MEASURED_ONLINE / CALIBRATION",
                   "M1 Beam4, verify every step, one start per placement, identical 1,024 requests and eight H100s. "
                   "Offered 6.75 and realized 7.112 requests/s. Labels on the right show valid completion within 30 s. "
                   "Generator and verifier replica counts change together. Queue counts are not GPU kernel demand.")


def budget_transfer_panel(series,root):
    source=root/"review/auto_pressure8/zero_budget_audit.json"
    if not source.is_file():
        return
    audit=json.loads(source.read_text())
    data=[]
    for name in ("A0","A1","A4","A6","A14"):
        m=audit["methods"][name]
        sel=m["choice"]
        if not sel or sel not in m["forecast_checks"]:
            continue
        row=m["forecast_checks"][sel]
        data.append(dict(method=name,selection=sel,forecast_sha256=audit["forecast_sha256"],
                         measured_sha256=audit["measured_sha256"],audit_source=str(source.relative_to(root)),
                         budget=audit["work"]["budget"],qps=audit["work"]["qps"],offered=audit["work"]["offered"],
                         regret=m["regret"],eligible=m["eligible"],**{k:row[k] for k in
                             ("predicted_p95_ms","observed_p95_ms","predicted_queue_growth_fraction",
                              "measured_queue_growth_fraction","effective_capacity_req_s")}))
    if not data:
        return
    fig,(left,right)=base(2,title="A model trained on 2–4 GPUs misses queue growth at the 8-GPU transfer point")
    for ax,fields,label,scale in [(left,("predicted_p95_ms","observed_p95_ms"),"Final answer p95 (s)",.001),
                                  (right,("predicted_queue_growth_fraction","measured_queue_growth_fraction"),
                                   "Net change / interior arrivals (%)",100)]:
        x=np.arange(len(data))
        ax.bar(x-.16,[r[fields[0]]*scale for r in data],width=.31,label="Sealed prediction",color="#366c91")
        ax.bar(x+.16,[r[fields[1]]*scale for r in data],width=.31,label="Observed",color="#31876d")
        ax.set(xticks=x,xticklabels=[r["method"] for r in data],ylabel=label)
        ax.axhline(0,color="#7d8790",lw=.5)
        ax.legend(frameon=False,fontsize=8)
    series.publish("fig09b_prospective_8g_transfer",fig,data,"SEALED PREDICTION / MEASURED CALIBRATION",
                   "Each model selected Agg DP8 in this test. True best within the four measured layouts was 5PD / 3V. "
                   "The prediction preceded the 8-GPU run. This is one calibration test, not the later Broad held-out suite.")


def verifier_burst_panel(series,root):
    from .measure import metric_values

    source=root/"m1_fixed_replay_v_arrival_burst_g3"/"native_burst.json.gz"
    if not source.is_file():
        return
    with gzip.open(source,"rt") as f:
        raw=json.load(f)
    digest=sha(source)
    rows=[]
    for arm in raw["arms"]:
        if not raw["jit_logs_examined"] or arm["jit_in_measurement"] or arm["groups"]!=arm["valid_groups"]:
            continue
        before=metric_values(arm["metrics_before"][0]["lines"])
        after=metric_values(arm["metrics_after"][0]["lines"])

        def average(k):
            delta=lambda s: after[f"vllm:{k}_{s}"]-before[f"vllm:{k}_{s}"]
            return delta("sum")/delta("count") if delta("count") else None

        queue=average("request_queue_time_seconds")
        rows.append(dict(source=str(source.relative_to(root)),sha256=digest,model_pair="m1",
            source_trace_sha256=raw["origin_sha256"],gpu=raw["gpu"],trial=arm["trial"],
            rate_candidates_s=arm["rate_candidates_s"],mode=arm["mode"],groups=arm["groups"],
            offer_tokens=arm["offered_input_tokens"],width=arm["width"],valid=arm["valid_candidates"],
            score_p95_ms=arm["latency_ms"]["p95"],dispatch_p95_ms=arm["dispatch_lag_ms"]["p95"],
            by_horizon=arm["by_horizon_candidates"],mean_native_queue_ms=1000*queue if queue is not None else None,
            mean_native_iteration_tokens=average("iteration_tokens_total")))
    if not rows:
        return
    fig,(left,right)=base(2,title="Bursty verifier arrivals increase scoring tails at the same mean demand")
    for mode,color,marker in (("even","#277b8b","o"),("burst","#bf613e","s")):
        mode_rows=[r for r in rows if r["mode"]==mode]
        x=[r["rate_candidates_s"]+(-.6 if i%2==0 else .6) for i,r in enumerate(mode_rows)]
        left.scatter(x,[r["score_p95_ms"] for r in mode_rows],c=color,marker=marker,label=mode.title(),s=41)
        y=[r for r in mode_rows if r["mean_native_queue_ms"] is not None]
        right.scatter([r["mean_native_iteration_tokens"] for r in y],
                      [r["mean_native_queue_ms"] for r in y],c=color,marker=marker,label=mode.title(),s=41)
    left.set(xlabel="Offered candidates per second",xticks=raw["rates"],ylabel="Scoring group p95 (ms)")
    right.set(xlabel="Mean native tokens per iteration",ylabel="Mean native queue per sequence (ms)",yscale="log")
    for ax in (left,right):
        ax.legend(frameon=False,fontsize=8)
    series.publish("fig10d_fixed_verifier_burst",fig,rows,"MEASURED_MICROBENCHMARK / FIXED_REPLAY",
                   "Identical PRM candidates, HTTP group size and 30-second offered rate within each pair. "
                   "Bursts align release to 500-ms boundaries. All groups finished before the horizon. "
                   "One Native start with a resident but inactive generator; no Live Search or GPU timing.")


def verifier_colocation_panel(series,root):
    sources=[root/n/"native_burst_summary.json" for n in (
        "m1_fixed_replay_v_arrival_burst_decode_g3","m1_fixed_replay_v_arrival_close_http_g3")]
    data=[]
    labels=("Even, D off","Burst, D off","Even, D on","Burst, D on")
    for source in sources:
        if not source.is_file():
            continue
        obj=json.loads(source.read_text())
        raw=source.with_name("native_burst.json.gz")
        raw_sha=sha(raw)
        closure=obj.get("force_close_http",False)
        for r in obj["arms"]:
            if r["latency_ms"]["p95"] is None:
                continue
            idx=(2 if r["decode_active"] else 0)+int(r["mode"]=="burst")
            data.append(dict(source=str(raw.relative_to(root)),summary_source=str(source.relative_to(root)),
                sha256=raw_sha,source_trace_sha256=obj["origin_sha256"],gpu=obj["gpu"],trial=r["trial"],
                mode=labels[idx],mode_index=idx,force_close_http=closure,decode_offer=r["decode_offered"],
                decode_complete=r["decode_completed"],decode_tbt_p99_ms=r["decode_tbt_ms"]["p99"],
                scorer_rate=r["rate_candidates_s"],scorer_offered=r["groups"]*r["width"],
                scorer_verified=r["valid_candidates"],scorer_done_by_horizon=r["by_horizon_candidates"],
                group_p95_ms=r["latency_ms"]["p95"],jit_count=len(r["jit_in_measurement"])))
    if not data:
        return
    fig,(left,right)=base(2,title="Activating a resident generator changes verifier completion and reply time")
    for closure,color,marker in ((False,"#317b97","o"),(True,"#af6944","s")):
        rows=[r for r in data if r["force_close_http"]==closure]
        labels_seen=False
        for idx in range(len(labels)):
            curr=[r for r in rows if r["mode_index"]==idx]
            if not curr:
                continue
            offset=.12 if closure else -.12
            at=np.linspace(idx+offset-.032,idx+offset+.032,len(curr))
            tag=None if labels_seen else ("Close HTTP" if closure else "Reuse HTTP")
            labels_seen=True
            left.scatter(at,[r["group_p95_ms"]/1000 for r in curr],c=color,marker=marker,s=28,label=tag)
            right.scatter(at,[r["scorer_done_by_horizon"]/r["scorer_offered"] for r in curr],
                          c=color,marker=marker,s=28,label=tag)
    for ax in (left,right):
        ax.set(xticks=range(len(labels)),xticklabels=labels)
        ax.tick_params(axis="x",labelrotation=18)
        ax.legend(frameon=False,fontsize=8)
    left.set(yscale="log",ylabel="Verifier group p95 (s, log scale)")
    right.set(ylim=(.65,1.03),ylabel="Valid candidates completed by 30 s")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    series.publish("fig10e_verifier_colocation_timing",fig,data,"MEASURED_MICROBENCHMARK / FIXED_REPLAY",
                   "One H100, resident weights fixed. Every arm offers 3,600 identical verifier candidates. "
                   "D-on arms add 240 matched fixed length generation requests. Failed groups remain in "
                   "the right denominator. One start per plotted transport; no Live Search or GPU interference attribution.")


def verifier_load_panel(series,root):
    suites=("m1_fixed_replay_v80_arrival_decode_g3","m1_fixed_replay_v_arrival_close_http_g3")
    rows=[]
    for name in suites:
        path=root/name/"native_burst_summary.json"
        if not path.is_file():
            return
        data=json.loads(path.read_text())
        source=path.with_name("native_burst.json.gz")
        digest=sha(source)
        for a in data["arms"]:
            offered=a["groups"]*a["width"]
            rows.append(dict(source=str(source.relative_to(root)),sha256=digest,gpu=data["gpu"],
                source_trace_sha256=data["origin_sha256"],trial=a["trial"],arrival=a["mode"],
                decode_active=a["decode_active"],decode_requests=a["decode_offered"],
                decode_completed=a["decode_completed"],scoring_rate_candidates_s=a["rate_candidates_s"],
                offered_candidates=offered,completed_candidates=a["valid_candidates"],
                completion_fraction=a["by_horizon_candidates"]/offered,
                score_p95_s=a["latency_ms"]["p95"]/1000,jit_count=len(a["jit_in_measurement"])))
    if not rows:
        return
    fig,(left,right)=base(2,title="The same resident generator load produces different outcomes at 80 and 120 scores/s")
    for j,(d,arrival) in enumerate((d,m) for d in (False,True) for m in ("even","burst")):
        data=[r for r in rows if r["decode_active"]==d and r["arrival"]==arrival]
        x=[r["scoring_rate_candidates_s"]+(j-1.5)*1.3+(i%2-.5)*.30 for i,r in enumerate(data)]
        style=dict(color=PHASE["v" if d else "pd"],marker="s" if arrival=="burst" else "o",s=37,
                   label=f"D {'on' if d else 'off'}, {arrival}")
        left.scatter(x,[r["score_p95_s"] for r in data],**style)
        right.scatter(x,[r["completion_fraction"] for r in data],**style)
    left.set(yscale="log",ylabel="Verifier group p95 (s, log scale)")
    right.set(ylim=(.65,1.03),ylabel="Valid candidates completed by 30 s")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (left,right):
        ax.set(xlabel="Offered candidates per second",xticks=(80,120))
        ax.legend(frameon=False,fontsize=7)
    series.publish("fig10f_fixed_colocation_load_boundary",fig,rows,"MEASURED_MICROBENCHMARK / FIXED_REPLAY",
                   "Each load is a separate start with the same H100 and model residency. Active D offers "
                   "240 fixed length generation calls in 30 s. The two points do not locate the maximum "
                   "capacity or a continuous-load threshold. Native HTTP connections are not reused.")


def physical(series,root):
    found=[]
    for p in sorted(root.glob("*_physical_*/*")):
        if p.name not in ("physical.json","scoring_profile.json","think_kernel_probe.json"):
            continue
        raw=json.loads(p.read_text())
        for x in raw.get("groups",[]):
            v=x.get("kernel_union_ms",x.get("kernel_union_ms_per_wave"))
            if v and v.get("p95") is not None:
                found.append(dict(source=str(p.relative_to(root)),trial=p.parent.name,
                    batch=x.get("batch",x.get("submitted_width")),shape=x.get("bucket",x.get("phase")),
                    qualifies=x.get("qualified",False),kernel_p95_ms=v["p95"]))
    if not found:
        return
    fig,(ax,)=base(title="Physical kernel observations after a Clean/Profile/Clean test",width=8.)
    names=sorted({x["trial"] for x in found})
    for i,tag in enumerate(names):
        good=[x for x in found if x["trial"]==tag and x["qualifies"]]
        if good:
            ax.scatter(np.full(len(good),i),[x["kernel_p95_ms"] for x in good],s=18,color="#267381")
        else:
            ax.text(i,.3,"No qualified cell",rotation=90,transform=ax.get_xaxis_transform(),ha="center",color="#a0593a")
    ax.set(yscale="log",ylabel="GPU kernel union p95 (ms per submitted wave)",xticks=range(len(names)))
    ax.set_xticklabels(names,rotation=34,fontsize=7)
    series.publish("fig05b_qualified_kernel_controls",fig,found,
                   "MEASURED_MICROBENCHMARK / DIAGNOSTIC OBSERVER FAILURES",
                   "Dots are qualified isolated captures only. Failed captures are kept in the source table, not promoted to online GPU demand.")
