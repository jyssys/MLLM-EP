"""Convert complete serving and physical receipts into separate evidence tables."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean,quantiles

from ..sd_pdv_motivation_discovery.analyze import greedy,read
from ..sd_pdv_motivation_discovery.serve import summarize
from ..sd_pdv_phase2.activity import merge,span,unpack
from ..sd_pdv_phase2.review import summarize_run,write_csv,write_json
from ..sd_pdv_phase3.overlap import measure
from ..sd_pdv_phase3.reporting import queue_metrics,reasons
from ..sd_pdv_phase4 import physical,region


def registered_devices(plan):
    gpus=set(region.devices(plan))
    for worker in plan["servers"]:
        gpus.update(worker.get("target_physical_gpus",()))
    return tuple(sorted(gpus))


def family(layout):
    if layout.startswith("agg_tp"):
        return "Agg"
    if layout in ("pd_tp2","pd_p_tp2","pd_dv_tp2"):
        return "P/DV"
    if layout.startswith("pipe2_"):
        return "PV/D"
    return region.family(layout)


def option(argv,key,default=None):
    return argv[argv.index(key)+1] if key in argv else default


def arrival_quartile_metrics(rows, violations):
    """Separate offered cohorts from good completions in time bins."""
    ordered=sorted(rows,key=lambda row:row["scheduled"])
    good_done=[row["done"] for row,fail in zip(rows,violations,strict=True) if not fail]
    cuts=[len(ordered)*i//4 for i in range(5)]
    quarterly=[]
    for start,stop in zip(cuts[:-1],cuts[1:],strict=True):
        chunk=ordered[start:stop]
        left=chunk[0]["scheduled"]
        right=ordered[min(stop,len(ordered)-1)]["scheduled"]
        out=summarize(chunk,left)
        elapsed=right-left
        in_bin=sum(left<=done<right for done in good_done)
        quarterly.append(dict(offered=out["offered"],completed=out["completed"],
                              slo_count=out["slo_count"],ttft_p95=out["ttft_ms"]["p95"],
                              tpot_p95=out["tpot_ms"]["p95"],arrival_bin_s=elapsed,
                              good_completions_during_bin=in_bin,
                              goodput_during_arrivals=in_bin/elapsed if elapsed>0 else None))
    return quarterly


def serving_row(path,data,plan,inv):
    devices=registered_devices(plan)
    row=summarize_run(path,data)
    argv=inv["argv"]
    workers=plan["servers"]
    flags=bool(data.get("correctness_only") or data.get("output_cap")
               or workers[0]["env"].get("VLLM_BATCH_INVARIANT")=="1")
    evidence=("OBSERVER_COHORT" if "window" in data else "CORRECTNESS_ONLY" if flags
              else "CUSTOM_ONLINE_MEASURED" if data.get("runtime") not in (None,"native")
              else "NATIVE_ONLINE_MEASURED")
    violations=[reasons(x) for x in data["rows"]]
    if sum(not fail for fail in violations)!=row["slo_count"]:
        raise ValueError(f"Recorded SLO disagrees with its request evidence: {path}")
    full=[snap for snap in data.get("queue",()) if snap and
          all("lines" in x and "time" in x for x in snap)]
    clean=dict(data,queue=full)
    drift,series=queue_metrics(clean)
    row.update(drift)
    row.update(region.arrivals_analysis(clean,violations))
    row.update(region.pressure_segments(data,violations))
    if row["offered_window_s"]>=180 and len(data["rows"])>=4:
        row["arrival_quartile_metrics"]=json.dumps(
            arrival_quartile_metrics(data["rows"],violations),separators=(",",":"))
    row.update(run=path.parent.parent.name,gpus=",".join(map(str,devices)),gpu_budget=len(devices),
               family=family(row["layout"]),evidence=evidence,
               split=data.get("split"),qps=data["qps"],arrival_seed=data.get("arrival_seed"),
               prompt_order_sha256=region.prompt_key(data),
               arrival_schedule_sha256=region.arrival_key(data),
               eligibility_at_least_90=row["slo_attainment"]>=.90,
               duration_class="SUSTAINED" if row["offered_window_s"]>=180 else "SCREEN_OR_REPEAT",
               gpu_normalized_goodput=row["goodput"]/len(devices),
               target_tp=max(w.get("target_tp",1) for w in workers),
               tp_by_worker=",".join(str(w.get("target_tp",1)) for w in workers),
               draft_tp_request=workers[0].get("draft_tp_request"),
               worker_roles=",".join(w["role"] for w in workers),
               per_engine_kv_gib=plan["kv_gib"],requested_total_kv_gib=inv.get("requested_total_kv_gib"),
               graph=plan["graph"],apc=plan["apc"],
               native_nccl_only="--native-nccl-only" in argv,
               batch_invariant=workers[0]["env"].get("VLLM_BATCH_INVARIANT")=="1",
               prefill_batch_tokens=option(argv,"--prefill-batch",8192),
               prefill_draft_enabled="--prefill-no-draft" not in argv,
               shared_policy=option(argv,"--shared-policy","phase4"),
               merge_us=option(argv,"--shared-merge-us",150),
               transport=option(argv,"--shared-transport"),
               peer_control="--peer-control" in argv,
               single_view="--shared-single-view" in argv,
               actor_pipeline=option(argv,"--actor-pipeline"),
               actor_wakeup="--actor-wakeup" in argv,
               actor_cpu_reply="--actor-cpu-reply" in argv,
               missing_queue_scrapes=len(data.get("queue",()))-len(full),
               natural_eos=any(x.get("natural") for x in data["rows"]))
    errors=Counter(k for e in violations for k in e)
    for metric in ("ttft","tpot","burst","e2e","incomplete_or_error","no_token_timing"):
        row["failure_"+metric]=errors[metric]
    f=path.parent/"device_memory.json"
    if f.is_file():
        peaks={}
        for sample in read(f)["rows"]:
            g=int(sample["gpu"])
            peaks[g]=max(peaks.get(g,0),sample["memory_used_bytes"])
        row["sampled_peak_vram_gib"]=json.dumps({g:round(n/(1<<30),3) for g,n in sorted(peaks.items())})
    return row,series


def field_p95(values):
    return quantiles(values,n=100,method="inclusive")[94] if len(values)>1 else next(iter(values),None)


def draft_batches(path,data):
    events=path.parent.parent/(path.parent.name+".draft_batches.jsonl")
    if not events.is_file():
        return None
    left,right=data["zero"],max(r["done"] for r in data["rows"])
    selected=[]
    with events.open() as stream:
        for line in stream:
            try:
                row=json.loads(line)
            except ValueError:
                # A final partial line can occur on failed termination.
                continue
            if left<=row["t"]<=right:
                selected.append(row)
    if not selected:
        return None
    counts=[sum(x["counts"]) for x in selected]
    merged=[c for c,x in zip(counts,selected,strict=True) if len(x["lanes"])>1]
    waits=[n for x in selected for n in x["queue_ms"]]
    byte_fields={}
    for key in ("feature_bytes","cpu_payload_bytes","peer_payload_bytes","reply_bytes"):
        if all(key in x for x in selected):
            total=sum(x[key] for x in selected)
            committed=data["summary"]["committed_tokens"]
            byte_fields[key]=total
            byte_fields[key+"_per_committed"]=total/committed if committed else None
    graphs=[x.get("full_graph_forwards") for x in selected]
    if all(x is not None for x in graphs):
        byte_fields.update(full_graph_forwards=sum(graphs),
                           full_graph_batch_fraction=sum(x>0 for x in graphs)/len(graphs))
    return dict(cohort=str(path),scope="after_warmup_first_offered_to_last_completion",
                batches=len(counts),merged_batches=len(merged),
                merge_fraction=len(merged)/len(counts),draft_rows=sum(counts),merged_rows=sum(merged),
                request_weighted_merge_fraction=sum(merged)/sum(counts),
                batch_mean=mean(counts),batch_p95=field_p95(counts),
                batch_size_histogram=json.dumps(dict(sorted(Counter(counts).items())),
                                                 separators=(",",":")),
                queue_wait_mean_ms=mean(waits),queue_wait_p95_ms=field_p95(waits),
                host_marshal_mean_ms=mean(x["marshal_ms"] for x in selected),
                host_submit_mean_ms=mean(x["submit_ms"] for x in selected),
                host_result_mean_ms=mean(x["encode_ms"] for x in selected),
                cohort_event_span_s=right-left,**byte_fields)


def physical_receipt(path,plan):
    servers=plan["servers"]
    if all(s.get("draft_residency")=="one_shared_actor" for s in servers):
        # Count each actual TP rank as one device, not as an independent Target.
        ranks=[s|dict(uuid=uuid) for s in servers for uuid in s.get("target_uuids",(s["uuid"],))]
        result=physical.shared_profile(path,plan|dict(servers=ranks))
    else:
        result=measure(path)
    devices={}
    for worker in servers:
        devices.update(zip(worker.get("target_uuids",(worker["uuid"],)),
                           worker.get("target_physical_gpus",(worker["gpu"],)),strict=True))
        if "draft_uuid" in worker:
            devices[worker["draft_uuid"]]=worker["draft_physical_gpu"]
        devices.update(zip(worker.get("draft_uuids",()),worker.get("draft_physical_gpus",()),
                           strict=True))
    result.update(gpus=",".join(map(str,registered_devices(plan))),physical_gpu_numbers=devices,
                  target_tp=max(s.get("target_tp",1) for s in servers),
                  launch_batch_shapes=launch_batch_shapes(path,servers),
                  copy_window=copy_window(path))
    return result


def copy_window(path):
    files=sorted(path.glob("gpu*.csv"))
    tags=[read(f.with_suffix(".ranges.json")) for f in files]
    if not tags or any(t.get("kernel_only",False) or "activity_device_uuid" not in t for t in tags):
        return dict(status="KERNEL_ONLY_OR_MISSING")
    cohort=read(sorted(path.glob("0*_*.json"))[1])
    lo,hi=cohort["window"]
    left=max(lo,max(t["clock_start"][1]*1e-9 for t in tags))
    right=min(hi,min(t["clock_end"][1]*1e-9 for t in tags))
    copies,kernels=[],[]
    for file in files:
        trace=unpack(file,left,right)
        kinds=trace["records"]["kind"]
        copies.append(trace["intervals"][kinds==b"X"])
        kernels.append(trace["intervals"][kinds==b"K"])
    total=sum(len(x) for x in copies)
    if not total:
        return dict(status="NO_PEER_COPY_RECORDS")
    return dict(status="PHYSICAL_COPY_INTERVALS",peer_records=total,
                peer_union_ms=span(merge(copies))/1e6,
                peer_outside_any_captured_kernel_ms=(span(merge(copies+kernels))
                                                    -span(merge(kernels)))/1e6,
                boundary="This is elapsed copy activity with no captured GPU kernel. "
                         "It is not an end-to-end dependency or synchronization measurement.")


def launch_batch_shapes(path,servers):
    # Count a TP group's logical Target forward once, on its leading rank.
    targets={f"gpu{s['gpu']}.ranges.json" for s in servers}
    actor={f"gpu{s['draft_physical_gpu']}.ranges.json" for s in servers
           if s.get("draft_residency")=="one_shared_actor"}
    tags={f.name:read(f) for f in sorted(path.glob("gpu*.ranges.json"))}
    if not tags:
        return {}
    left=max(t["clock_start"][1] for t in tags.values())
    right=min(t["clock_end"][1] for t in tags.values())
    verify,draft,mixed,target_tokens=[],[],[],[]
    for name,tag in tags.items():
        for r in tag["ranges"]:
            shape=r.get("shape") or {}
            if not left<=r["start_ns"]<right or not shape.get("req"):
                continue
            if name in targets and r["label"]=="TARGET":
                if shape["counts"][1]:
                    verify.append(shape["counts"][1])
                    target_tokens.append(sum(shape["tokens"]))
                    mixed.append(bool(shape["counts"][0]))
            elif ((name in actor or not actor) and r["label"]=="D"):
                draft.append(len(shape["req"]))
    return dict(scope="Logical forward launch metadata in common capture interval",
                target_verify_forwards=len(verify),target_verify_requests_mean=mean(verify) if verify else None,
                target_verify_requests_p95=field_p95(verify),
                target_input_tokens_mean=mean(target_tokens) if target_tokens else None,
                verify_batches_with_prefill=sum(mixed),pure_draft_forward_ranges=len(draft),
                pure_draft_requests_mean=mean(draft) if draft else None,
                pure_draft_requests_p95=field_p95(draft))


def correctness_key(row):
    # Mixed TP handoff needs a reference with the same stage TP on each side.
    tp=(row["tp_by_worker"] if row["layout"] in ("pd_p_tp2","pd_dv_tp2") else row["target_tp"])
    return (tp,row["prompt_order_sha256"],row["arrival_schedule_sha256"],
            row["graph"],row["native_nccl_only"],row["apc"],row["batch_invariant"])


def read_all(root,with_profiles):
    online,queues,batches,gates,failures,profiles,weights=[],[],[],[],[],[],[]
    references={}
    candidates=[]
    for arm in sorted((root/"runs").glob("*/*/plan.json")):
        plan=read(arm)
        base=arm.parent
        inv=base.parent/"invocation.json"
        if "servers" not in plan or not inv.is_file():
            continue
        files=sorted(base.glob("0*_*.json"))
        if not files:
            failures.append(dict(source=str(base),failure="NO_ONLINE_RECEIPT"))
        for f in files:
            data=read(f)
            if not data.get("summary") or not data.get("rows"):
                failures.append(dict(source=str(f),failure=data.get("status","NO_ROWS")))
                continue
            row,series=serving_row(f,data,plan,read(inv))
            online.append(row)
            queues.extend(dict(source=str(f),**x) for x in series)
            if not data.get("profile") and (batch:=draft_batches(f,data)):
                batches.append(batch|dict(run=row["run"],layout=row["layout"],workload=row["workload"],
                    qps=row["qps"],gpus=row["gpus"],policy=row["shared_policy"],transport=row["transport"],
                    peer_control=row["peer_control"],warmup_excluded=True))
            if row["evidence"]=="CORRECTNESS_ONLY" and not data.get("expected_cancellation"):
                key=correctness_key(row)
                if row["method"]=="ar" and row["completed"]==row["offered"]:
                    references.setdefault(key,[]).append((f,data["rows"],row["gpus"],row["layout"]))
                elif row["method"]!="ar":
                    candidates.append((row,f,data["rows"]))
        if with_profiles and any(base.glob("gpu*.csv")):
            try:
                profiles.append(physical_receipt(base,plan))
            except (ValueError,KeyError,OSError) as exc:
                failures.append(dict(source=str(base),failure="UNQUALIFIED_OR_INCOMPLETE_CAPTURE",
                                     detail=str(exc)))
        for log in sorted(base.glob("*.log")):
            with log.open(errors="replace") as stream:
                for line in stream:
                    marker="SD5 WEIGHT_STORAGE "
                    if marker in line:
                        weights.append(json.loads(line.split(marker,1)[1])|dict(log=str(log)))
    for row,f,rows in candidates:
        matches=references.get(correctness_key(row),[])
        if matches:
            ref=min(matches,key=lambda x:(x[2]!=row["gpus"],x[3]!=row["layout"]))
            exact=greedy(dict(rows=rows),dict(rows=ref[1]))
            gates.append(dict(candidate=str(f),reference=str(ref[0]),target_tp=row["target_tp"],
                              candidate_gpus=row["gpus"],ar_gpus=ref[2],method=row["method"],
                              run=row["run"],layout=row["layout"],workload=row["workload"],qps=row["qps"],
                              offered=row["offered"],scope="GREEDY_FULL_OUTPUT_ONLY",
                              passed=exact["exact"]==exact["paired"]==row["offered"],**exact))
    return online,queues,batches,gates,failures,profiles,weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--physical",action="store_true")
    p.add_argument("--exclusions",type=Path,help="Explicit Runtime holds. Keep raw SLO metrics.")
    a=p.parse_args()
    a.out.mkdir(parents=True)
    online,queues,batches,gates,failures,profiles,weights=read_all(a.root,a.physical)
    rules=read(a.exclusions) if a.exclusions else []
    for row in online:
        if row["evidence"] not in ("NATIVE_ONLINE_MEASURED","CUSTOM_ONLINE_MEASURED"):
            continue
        matching=[r for r in rules if all(row[k]==v for k,v in r["match"].items())]
        row["eligible_for_placement_comparison"]=not matching
        if matching:
            row["runtime_hold"]=" | ".join(r["reason"] for r in matching)
    for name,rows in (("serving",online),("queues",queues),("draft_batches",batches),
                      ("physical",[physical.profile_row(p) for p in profiles])):
        if rows:
            write_csv(a.out/(name+".csv"),rows)
    for name,rows in (("correctness",gates),("receipt_failures",failures),("physical",profiles),
                      ("weight_allocations",weights)):
        write_json(a.out/(name+".json"),rows)
    print("serving",len(online),"batch receipts",len(batches),
          "correctness gates",len(gates),"capture receipts",len(profiles),"failures",len(failures))


if __name__=="__main__":
    main()
