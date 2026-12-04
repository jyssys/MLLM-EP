"""Recalculate the campaign's quality, online and work-accounting evidence."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean,stdev

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.quality import paired_ci, qa_pair


def read(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf8") as f:
            return json.load(f)
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        if rows:
            out=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)


def p95(values):
    return percentile(list(values),.95)


def quality(case,label,base):
    paired=[dict(task=r["task"],delta=r["f1"]-base[r["id"]]["f1"]) for r in case]
    if len(paired) != len(base) or len({r["id"] for r in case})!=len(base):
        raise ValueError("Quality must pair every case against one full reference.")
    groups=defaultdict(list)
    for row in paired:
        groups[row["task"]].append(row["delta"])
    ci=paired_ci(paired)
    native=sum(r.get("native_work",{}).get("estimated_flop",0) for r in case)
    p=sum(r.get("p_work",{}).get("estimated_flop",0) for r in case)
    d=sum(r.get("d_work",{}).get("estimated_flop",0) for r in case)
    return dict(arm=label,n=len(case),f1=mean(r["f1"] for r in case),em=mean(r["em"] for r in case),
                delta=mean(r["delta"] for r in paired),ci_low=ci[0],ci_high=ci[1],
                **{f"delta_{task}":mean(v) for task,v in groups.items()},
                quality_gate=ci[0]>=-.01 and min(map(mean,groups.values()))>=-.05,
                greedy_matches=sum(r.get("output_ids")==base[r["id"]].get("output_ids") for r in case),
                cap_hits=sum(r["finish"]=="length" for r in case),
                input_tokens=sum(r.get("tokens",0) for r in case),
                reduced_target_rows=sum(r.get("used_non_salient_rows",0) for r in case),
                recovery_rows=sum(r.get("recovered_rows",0) for r in case),
                d_to_p_bytes=sum(r.get("d_to_p_bytes",0) for r in case),
                p_to_d_bytes=sum(r.get("p_to_d_bytes",0) for r in case),
                structural_p_reduction=1-p/native if native else None,
                structural_total_reduction=1-(p+d)/native if native else None,
                mean_p_ms=mean(r.get("p_prefill_integration_ms",0) for r in case),
                mean_d_ms=mean(r.get("d_prefill_ms",0) for r in case),
                mean_merge_ms=mean(r.get("p_to_d_merge_ms",0) for r in case),
                mean_cpu_scorer_ms=mean(r.get("selection_ms",0) for r in case),
                mean_draft_ms=mean(r.get("draft_score_wall_ms",0) for r in case),
                mean_first_logit_rms=mean(r.get("logit_relative_rms",0) for r in case))


def timeline_checks(value):
    pending=[]
    live_decode=set()
    for event in value["timeline"]:
        rid=event["id"]
        kind=event["event"]
        if kind=="arrival":
            pending.append(rid)
        elif kind=="p_start":
            if not pending or pending.pop(0)!=rid:
                raise ValueError("P did not respect FIFO.")
        elif kind=="decode_start":
            live_decode.add(rid)
        elif kind=="decode_end":
            live_decode.remove(rid)
        elif kind=="bg_start":
            if rid not in pending:
                raise ValueError("D looked at a non-pending request.")
            if live_decode or event.get("ready")!=0:
                raise ValueError("D submitted optional work with observable Decode pending.")
    if pending or live_decode:
        raise ValueError("A cohort did not drain.")


def online_details(value,tag,answers):
    timeline_checks(value)
    origin=value["origin_ms"]
    duration=(max(r["d_end"] for r in value["records"])-origin)/1000
    opts=value["options"]
    clean, all_tbt = [], []
    for r in value["records"]:
        ts=r["token_ms"]
        gaps=[y-x for x,y in zip(ts,ts[1:]) if y>x]
        all_tbt.extend(gaps)
        tp=(ts[-1]-ts[0])/(len(ts)-1) if len(ts)>1 else None
        tt=(ts[0]-r["arrival"]) if ts else (r["d_end"]-r["arrival"])
        ok=bool(ts) and (tp is None or tp<=33) and max(gaps,default=0)<=34
        assert ok==r["decode_pass"] and (ok and tt<=5000)==r["joint_pass"]
        assert len(ts)==len(r["output_ids"])
        native=r["native_work"]["estimated_flop"]
        used=r["used_d_work"]["estimated_flop"]
        p,d=r["p_work"]["estimated_flop"],r["d_work"]["estimated_flop"]
        item=dict(run=tag,arm=opts["variant"],id=r["id"],task=r["task"],input_tokens=r["input_tokens"],
                  output_tokens=len(ts),client_ttft_ms=tt,tpot_ms=tp,tbt_max_ms=max(gaps,default=0),
                  p_start_ms=r["p_start"]-origin,p_end_ms=r["p_end"]-origin,
                  arrival_ms=r["arrival"]-origin,p_queue_ms=r["p_start"]-r["arrival"],
                  p_service_ms=r["p_end"]-r["p_start"],d_merge_ms=r["d_merge_ms"],
                  fallback=r["fallback"],prepared_spans=r["completed_spans"],
                  planned_spans=r.get("planned_span_count"),reused_rows=r["reuse_rows"],
                  recovered_rows=r["recovery_rows"],unfinished_layers=r["state_at_claim"]["unfinished_layers"],
                  d_pause=r["pauses"],d_resume=r["resumes"],
                  bg_wall_ms=sum(v["end"]-v["start"] for v in r["quanta"]),
                  p_work_reduction=1-p/native,total_target_work_reduction=1-(p+d)/native,
                  background_flop=d,unused_background_flop=d-used,
                  d_to_p_bytes=r["d_to_p_bytes"],p_to_d_bytes=r["p_to_d_bytes"],
                  decode_pass=ok,joint_pass=ok and tt<=5000)
        if not opts["fixed"] and r["id"] in answers:
            scores=[qa_pair(r["decoded"],s) for s in answers[r["id"]]]
            item.update(f1=max(f for f,_ in scores),em=max(e for _,e in scores),finish=r["finish"])
        clean.append(item)
    s=value["summary"]
    assert abs(p95(r["client_ttft_ms"] for r in clean)-s["ttft_ms"]["p95"])<1e-6
    assert sum(i["joint_pass"] for i in clean)==s["joint_pass"]
    good=sum(r["output_tokens"] for r in clean if r["joint_pass"])/duration
    assert abs(good-s["joint_out_tok_s"])<1e-6
    group_started=sum(1 for r in value["records"] if r["quanta"])
    partial=sum(1 for r in clean if r["prepared_spans"])
    planned=sum(r["planned_spans"] or 0 for r in clean)
    quanta=[q for r in value["records"] for q in r["quanta"]]
    tab=dict(run=tag,arm=opts["variant"],scope=value["scope"],gpu_uuids=" ".join(value["gpu_uuids"]),
             calibration_policy=value.get("calibration_policy","early_screen"),calibration_sha256=value.get("calibration_sha256"),
             manifest_sha256=value["manifest_sha256"],model_revision=value["model_revision"],
             roi_s=duration,fixed_out=opts["fixed"],offered_qps=s["offered_qps"],offered=len(clean),
             ttft_p50_ms=s["ttft_ms"]["p50"],ttft_p95_ms=s["ttft_ms"]["p95"],ttft_p99_ms=s["ttft_ms"]["p99"],
             tpot_p95_ms=s["tpot_ms"]["p95"],tbt_p99_ms=s["tbt_ms"]["p99"],tbt_max_ms=s["tbt_ms"]["max"],
             decode_pass=s["decode_pass"],joint_pass=s["joint_pass"],output_tok_s=s["raw_out_tok_s"],
             joint_output_tok_s=good,p_queue_p95_ms=s["queue_ms"]["p95"],
             p_service_mean_ms=mean(r["p_service_ms"] for r in clean),d_merge_mean_ms=mean(r["d_merge_ms"] for r in clean),
             p_reduction=s["p_work_reduction"],total_reduction=s["total_target_work_reduction"],
             guard_trips=s["guard_trips"],overrun_with_ready=s["d_handoffs_ready_during_background"],
             bg_quantum_p95_ms=p95(q["end"]-q["start"] for q in quanta) if quanta else None,
             bg_quantum_max_ms=max((q["end"]-q["start"] for q in quanta),default=None),
             fallback=s["fallbacks"],estimated_before_claim=s["estimator_done_before_claim"],
             prep_any=partial,prep_all=s["requests_with_all_spans_ready"],planned_spans=planned,
             completed_spans=sum(r["prepared_spans"] for r in clean),bg_req=group_started,
             reuse_req=s["requests_with_any_reuse"],resumes=s["resumes"],pauses=s["pauses"],
             n_resume_and_reuse=sum(r["d_resume"]>0 and r["reused_rows"]>0 for r in clean),
             d_draft_reused=s.get("d_draft_reused",0),d_draft_fallback=s.get("d_draft_fallback",0),
             d_draft_wasted_ms=s.get("d_draft_wasted_ms",0),
             background_flop=s["background_flop"],unused_background_flop=s["unused_background_flop"],
             d_host_no_decode_ms=s["d_host_no_decode_ms"],d_background_ms=s["d_background_ms"],
             d_background_overlap_p_ms=s["d_background_overlap_p_host_ms"],
             d_host_quiet_use=s["d_background_ms"]/s["d_host_no_decode_ms"] if s["d_host_no_decode_ms"]>0 else None,
             max_decode_batch=s.get("max_decode_batch"),bg_reserved_bytes=s["max_background_reserved_bytes"],
             f1=mean(r["f1"] for r in clean) if all("f1" in r for r in clean) else None)
    return tab,clean


def compare_starts(proto):
    rows=[]
    for prefix,candidate in (("online_asym_reduced_natural","asym"),("online_p_ffn_natural","p_ffn"),
                             ("online_strict_cal","asym")):
        selected=defaultdict(dict)
        for r in proto:
            if r["run"].startswith(prefix) and r["offered"]==80 and r["arm"] in ("full",candidate):
                selected[r["run"]][r["arm"]]=r
        pairs=[(run,arms[candidate],arms["full"]) for run,arms in sorted(selected.items()) if len(arms)==2]
        if len(pairs)!=3:
            continue
        for key in ("ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","joint_output_tok_s"):
            ratio=[a[key]/b[key] for _,a,b in pairs]
            logs=[math.log(x) for x in ratio]
            mu=mean(logs)
            # Descriptive small-n Student interval on paired log-ratios (df=2).
            half=4.30265273*stdev(logs)/math.sqrt(3)
            rows.append(dict(series=prefix,arm=candidate,metric=key,n_independent_starts=3,arithmetic_mean_ratio=mean(ratio),
                             geomean_ratio=math.exp(mu),ci_low=math.exp(mu-half),ci_high=math.exp(mu+half),
                             start1_ratio=ratio[0],start2_ratio=ratio[1],start3_ratio=ratio[2]))
    return rows


def online_quality(detail):
    groups=defaultdict(lambda:defaultdict(list))
    for r in detail:
        if "f1" in r:
            groups[r["run"]][r["arm"]].append(r)
    out=[]
    for run,arms in groups.items():
        if "full" not in arms:
            continue
        base={r["id"]:r["f1"] for r in arms["full"]}
        for arm,rows in arms.items():
            delta=[dict(task=r["task"],delta=r["f1"]-base[r["id"]]) for r in rows]
            lo,hi=paired_ci(delta)
            task={t:mean(d["delta"] for d in delta if d["task"]==t) for t in sorted({d["task"] for d in delta})}
            out.append(dict(run=run,arm=arm,n=len(rows),f1=mean(r["f1"] for r in rows),delta=mean(d["delta"] for d in delta),
                            ci_lo=lo,ci_hi=hi,gate=lo>=-.01 and min(task.values())>=-.05,
                            **{f"delta_{k}":v for k,v in task.items()}))
    return out


def native_table(value,tag,arm):
    s=value["summary"]
    return dict(run=tag,arm=arm,scope="MEASURED_ONLINE_SCREEN",offered=s["offered"],
                offered_qps=s["offered_qps_realized"],completed=s["completed"],failed=s["failed"],
                manifest_sha256=value["manifest_sha256"],roi_s=s["duration_s"],
                ttft_p50_ms=s["ttft_ms"]["p50"],ttft_p95_ms=s["ttft_ms"]["p95"],ttft_p99_ms=s["ttft_ms"]["p99"],
                tbt_p99_ms=s["tbt_ms"]["p99"],tbt_max_ms=s["tbt_ms"].get("max"),
                tpot_p95_ms=s["tpot_ms"]["p95"],decode_pass=s["decode_pass"],joint_pass=s["joint_pass"],
                output_tok_s=s["output_tok_s"],joint_output_tok_s=s["joint_output_tok_s"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    answers={r["id"]:r["answer"] for r in read(a.manifest)["rows"]}
    quality_rows=[]
    for path in sorted(a.evidence.glob("c[123]_*.json.gz")):
        value=read(path)
        base={r["id"]:r for r in value["data"][0]["rows"]}
        quality_rows.extend(dict(run=path.name.removesuffix(".json.gz"),scope=value["scope"],
                                 **quality(z["rows"],z["config"]["arm"],base)) for z in value["data"])
    proto,per_request,native,native_requests=[],[],[],[]
    for path in sorted(a.evidence.glob("*/*.json.gz")):
        if path.parent.name.startswith(("online_","natural_graph_repro")):
            value=read(path)
            row,detail=online_details(value,path.parent.name,answers)
            proto.append(row)
            per_request.extend(detail)
        if path.parent.name.startswith("native_") and (path.name.startswith("fixed") or path.name=="natural.json.gz"):
            value=read(path)
            native.append(native_table(value,path.parent.name,path.name.removesuffix(".json.gz")))
            for r in value["rows"]:
                branch=r["branches"][0] if r["branches"] else None
                native_requests.append(dict(run=path.parent.name,arm=path.name.removesuffix(".json.gz"),
                                            id=r["id"],task=r["task"],input_tokens=r["input_tokens"],
                                            status=r["status"],ttft_ms=branch.get("ttft_ms") if branch else None,
                                            output_tokens=len(branch["token_ids"]) if branch else 0))
    ruler=[]
    for path in sorted(a.evidence.glob("ruler_quality_*.json.gz")):
        groups=defaultdict(list)
        for r in read(path)["records"]:
            groups[(r["arm"],r["nominal_length"])].append(r)
        ruler.extend(dict(arm=key[0],nominal_length=key[1],n=len(rs),accuracy=mean(r["ret"] for r in rs),
                          mean_input_tokens=mean(r["full_tokens"] for r in rs),
                          target_tokens_ratio=sum(r["target_tokens"] for r in rs)/sum(r["full_tokens"] for r in rs),
                          avg_prefill_ms=mean(r["prefill_ms"] for r in rs),avg_draft_ms=mean(r["draft_ms"] for r in rs),
                          cap_hits=sum(r["stop"]=="length" for r in rs)) for key,rs in sorted(groups.items()))
    for name,rows in (("quality",quality_rows),("online",proto),("online_requests",per_request),
                      ("native",native),("native_requests",native_requests),("ruler",ruler),
                      ("paired_starts",compare_starts(proto)),("online_quality",online_quality(per_request))):
        save_csv(a.out/f"{name}.csv",rows)
    print(json.dumps(dict(quality=len(quality_rows),online=len(proto),native=len(native),ruler=len(ruler))))


if __name__=="__main__":
    main()
