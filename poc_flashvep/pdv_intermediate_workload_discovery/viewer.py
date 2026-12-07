"""Render a self-contained advisor viewer from Native request traces."""

import argparse
import json
from pathlib import Path

from .collect import raw
from .trace_audit import account


def replica_sets(lanes):
    answer={}
    for lane in lanes:
        for g in lane["gpu"]:
            answer.setdefault(g,set()).add("PD" if lane["role"]=="agg" else lane["role"].upper())
    return {g:"+".join(sorted(v)) for g,v in sorted(answer.items())}


def series(events,where):
    edges={}
    for r in events:
        if where(r):
            edges[r[0]]=edges.get(r[0],0)+1
            edges[r[1]]=edges.get(r[1],0)-1
    total=0
    points=[[0,0]]
    for t in sorted(edges):
        total+=edges[t]
        points.append([t,total])
    return points


def frame(run, root, device, device_state=None):
    x=raw(root/run["path"])
    ready=json.loads(Path(x["settings"]["ready"]).read_text())
    zero=x["zero"]
    def stamp(s):
        return round(s-zero,5)
    requests=[]
    all_events=[]
    for row in x["rows"]:
        complete=row["status"]=="OK"
        summary=account(row) if complete else None
        key=summary["critical_chain"] if summary else []
        feedback=row.get("feedback_wait_ms")
        req=dict(id=row["id"],arrive=stamp(row["scheduled"]),end=stamp(row["done"]),
                 correct=row.get("correct") if complete else None,verified=bool(row.get("verified")),
                 status=row["status"],failure=row.get("error","").split(":",1)[0] if not complete else "",
                 feedback_ms=round(feedback,2) if feedback is not None else None,
                 edges=[],events=[])
        for event in row.get("dag",()):
            k=event["id"]
            spans=[]
            if event["phase"]=="generation":
                if event.get("p_gpu") and "p_ready" in event:
                    spans.append(("P",event["p_gpu"],event["p_submit"],event["p_ready"]))
                for item in event.get("emissions",()):
                    if "d_ready" in item:
                        role="PD" if event.get("local_append") or not event.get("p_gpu") else "D"
                        spans.append((role,item["gpu"],item["d_submit"],item["d_ready"]))
            if event["phase"]=="verification" and "v_ready" in event:
                if "v_verdict_submit" in event:
                    spans.append(("V critique",event["v_gpu"],event["v_submit"],event["v_critique_ready"]))
                    spans.append(("V verdict",event["v_gpu"],event["v_verdict_submit"],event["v_ready"]))
                else:
                    spans.append(("V",event["v_gpu"],event["v_submit"],event["v_ready"]))
            for role,gpus,a,b in spans:
                for g in gpus:
                    req["events"].append([stamp(a),stamp(b),g,role,k,event.get("round"),
                                          event.get("branches",[]),k in key])
            req["edges"].append([k,event["parents"],stamp(event["started"]),
                                 stamp(event["ended"]) if "ended" in event else None])
            if event["phase"]=="verification" and "v_submit" in event:
                start=event["v_submit"]
                end=min(event.get("v_ready",row["done"]),row["done"])
                if end>start:
                    all_events.append([stamp(start),stamp(end),"V"])
        all_events.append([req["arrive"],req["end"],"User"])
        requests.append(req)
    cfg=run["settings"]
    generator_lane=next((x for x in ready["lanes"] if x["role"]!="v"),{})
    generator_cmd=generator_lane.get("cmd",[])
    if "--model" in generator_cmd:
        p=Path(generator_cmd[generator_cmd.index("--model")+1])
        generator=p.parent.parent.name.split("--")[-1] if p.parent.name=="snapshots" else p.name
    else:
        generator=run["generator_revision"][:12]
    native_queue=[]
    for sample in x.get("capacity_counters",[]):
        values={}
        for worker in sample["workers"]:
            counts=[float(line.split()[-1]) for line in worker.get("lines",[])
                    if line.startswith("vllm:num_requests_waiting{")]
            if counts:
                key="v" if worker["role"]=="v" else "g"
                values[key]=values.get(key,0)+sum(counts)
        if values:
            native_queue.append([stamp(sample["time"]),values.get("g"),values.get("v")])
    return dict(name=run["experiment"]+" / "+run["case"]+" / "+run["arm"],
        source_sha256=run["sha256"],arrival_key=run["arrival_input_key"],workload=run["dataset"],
        model=Path(run["verifier_revision"]).name,generator=generator,
        verifier=cfg.get("verifier"),policy=cfg.get("algorithm"),qps=run["qps"],count=run["offered"],
        search_width=cfg.get("width"),verify_every=cfg.get("verify_every"),
        qualified=run["qualified"],pc=replica_sets(ready["lanes"]),requests=requests,
        q_user=series(all_events,lambda r:r[2]=="User"),q_v=series(all_events,lambda r:r[2]=="V"),
        native_queue=native_queue,sample_period=cfg.get("counter_period"),
        p95=run["final_ms"]["p95"],accuracy=run["accuracy"],valid=run["verified"],d30=run["deadline"]["30"],
        decode=run["interactive"]["decode_pass"],evidence="MEASURED_NATIVE_HOST_TRACE",
        physical=device,device_state=device_state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","summary","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--run",action="append",required=True,help="Substring identifying a Native trace.")
    p.add_argument("--device-timeline",type=Path,action="append",default=[])
    a=p.parse_args()
    receipt=json.loads(a.summary.read_text())
    traces={k["source_observed_trace_sha256"]:k for f in a.device_timeline
            if (k:=json.loads(f.read_text()))["scope"]=="MEASURED_DEVICE_AGGREGATE_TIMELINE"}
    observed=[]
    for run in receipt["runs"]:
        if not any(s in run["path"] for s in a.run):
            continue
        physical=None
        device_state=None
        for d in receipt["device"]:
            if run.get("device_receipt")!=d["result"]:
                continue
            device_state=d["evidence"]
            if device_state.startswith("QUALIFIED_DEVICE_"):
                physical=dict(share=d["qualified_v_service_share"],
                              gpu_seconds=d["activity"]["gpu_seconds"],
                              fractions=d["activity"]["gpu_busy_fraction"],
                              evidence=d["evidence"],
                              qualification=d["observer_qualification"],
                              timeline=traces.get(run["sha256"]))
        observed.append(frame(run,a.root,physical,device_state))
    if not observed:
        p.error("No matching Native traces.")
    html=Path(__file__).with_name("viewer_template.html").read_text()
    encoded=json.dumps(observed,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        f.write(html.replace("/*__PDVI_ACTUAL_DATA__*/",encoded))
    print(f"{len(observed)} actual Native traces written to {a.out}.")


if __name__=="__main__":
    main()
