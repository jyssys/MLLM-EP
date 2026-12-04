"""Recalculate online summaries, host interference, and independent-start pairs."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter,defaultdict
import csv
import gzip
import json
from math import exp,isclose,log,sqrt
from pathlib import Path
from statistics import mean,stdev

from ..pd_grammar_aware_serving.run import combine_metrics
from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.bench import SLO
from ..pd_tts_salience_workload_reduction.profile_b import union
from ..pd_tts_salience_workload_reduction.serve import sha, write
from .run import good_decode, remeasure


def read(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def within_slo(request):
    if request["status"]!="OK":
        return False
    branches=request["branches"]
    final=request.get("final_ms",max(b["completion_ms"] for b in branches))
    return (min(b["times"][0] for b in branches)<=SLO["ttft_ms"] and
            all(good_decode(b) for b in branches) and final<=SLO["final_ms"])


def host_overlap(data,ready):
    """Association of client token gaps with V HTTP intervals, not GPU overlap."""
    placed={row["index"]:tuple(row["gpu"]) for row in ready["lanes"]}
    spans=defaultdict(list)
    samples=defaultdict(list)
    for row in data["rows"]:
        for event in row["verifications"]:
            if "v_ready" in event:
                spans[placed[event["verifier_index"]]].append((event["v_submit"],event["v_ready"]))
    spans={gpu:union(group,-1e20,1e20) for gpu,group in spans.items()}
    starts={gpu:[a for a,_ in group] for gpu,group in spans.items()}
    for row in data["rows"]:
        if row["status"]!="OK" or len(row["generations"])!=1:
            continue
        gpu=tuple(row["generations"][0]["d_gpu"])
        for branch in row["branches"]:
            for x,y in zip(branch["times"],branch["times"][1:]):
                if y<=x:
                    continue
                first=row["scheduled"]+x/1000
                last=row["scheduled"]+y/1000
                j=bisect_right(starts.get(gpu,[]),last)-1
                shared=(j>=0 and spans[gpu][j][1]>first)
                samples["shared_v_http" if shared else "no_shared_v_http"].append(y-x)
    return {tag:dict(count=len(v),p95=percentile(v,.95),p99=percentile(v,.99),
                     gap_over_34ms=sum(x>34. for x in v)) for tag,v in samples.items()}


def task_quality(rows):
    groups=defaultdict(Counter)
    for r in rows:
        table=groups[r["task"]]
        table["offered"]+=1
        if r["status"]=="OK":
            table["completed"]+=1
            for key in ("correct","first_correct","any_correct"):
                table[key]+=bool(r[key])
            table["cap_branches"]+=sum(b["finish_reason"]=="length" for b in r["branches"])
            table["branches"]+=len(r["branches"])
    return groups


def serial_ci(ratios):
    # Independent paired server starts are the samples. n=3 and n=4 are
    # enough for Student-t intervals, but do not imply a narrow interval.
    critical={3:4.30265273,4:3.18244631,5:2.77644511,6:2.57058184}
    n=len(ratios)
    if n not in critical or any(x<=0 for x in ratios):
        return None
    z=[log(x) for x in ratios]
    m=mean(z)
    h=critical[n]*stdev(z)/sqrt(n)
    return [exp(m),exp(m-h),exp(m+h)]


def run_rows(paths,base,stage):
    for path in paths:
        data=read(path)
        settings=data["settings"]
        ready_path=Path(settings["ready"])
        if not ready_path.is_file():
            pieces=ready_path.parts
            for key in ("pdv","grammar"):
                if key in pieces:
                    candidate=base.joinpath(*pieces[pieces.index(key):])
                    if candidate.is_file():
                        ready_path=candidate
                        break
        if not ready_path.is_file():
            ready_path=path.parent/"ready.json"
        if not ready_path.is_file():
            ready_path=path.parent/"server/ready.json"
        receipt=json.loads(ready_path.read_text())
        layout=receipt.get("layout",["pd" if lane["role"]=="agg" else lane["role"]
                                    for lane in receipt["lanes"]])
        gpus=receipt.get("requested_gpus",sorted({g for lane in receipt["lanes"] for g in lane["gpu"]}))
        role="/".join(r.upper() for r in layout)
        raw=data["summary"]
        measured=(remeasure(data["rows"],data["zero"],len(layout),data.get("server_work_drain"))
                  if stage=="A" else combine_metrics(data["rows"],data["zero"]))
        for m,j in (("ttft_ms","p95"),("tpot_ms","p95"),("tbt_ms","p99"),
                    ("time_to_vote_ms","p95")):
            x,y=raw[m][j],measured[m][j]
            if x is not None and not isclose(x,y,rel_tol=1e-9):
                raise ValueError(f"Summary mismatch for {path}: {m}.{j}")
        if raw["completed"]!=measured["completed"] or raw["joint_pass"]!=measured["joint_pass"]:
            raise ValueError(f"Request accounting mismatch: {path}")
        result=dict(file=path.relative_to(base).as_posix(),sha256=sha(path),
                    stage=stage,layout=role,gpus=",".join(map(str,gpus)),
                    startup=receipt.get("started_epoch",receipt.get("epoch")),
                    algorithm=settings.get("algorithm",settings.get("mode")),
                    overlap=settings.get("overlap"),qps=settings["qps"],count=settings["count"],
                    arrival_seed=settings["arrival_seed"],client_sha256=data["client_sha256"],
                    manifest_sha256=data["manifest_sha256"],runtime=settings.get("runtime","vllm"),
                    model=Path(settings["model"]).name,
                    requested_sample_count=settings.get("n"),gpu_budget=len(layout),
                    offered_qps=raw["offered_qps_realized"],duration_s=raw["duration_s"],
                    completed=raw["completed"],offered=raw["offered"],
                    ttft_p50_ms=raw["ttft_ms"]["p50"],ttft_p95_ms=raw["ttft_ms"]["p95"],
                    ttft_p99_ms=raw["ttft_ms"]["p99"],tpot_p95_ms=raw["tpot_ms"]["p95"],
                    tbt_p99_ms=raw["tbt_ms"]["p99"],tbt_max_ms=raw["tbt_ms"]["max"],
                    final_p95_ms=raw["time_to_vote_ms"]["p95"],
                    output_tokens=raw["output_tokens"],output_tok_s=raw["output_tok_s"],
                    request_s=raw["completed_req_s"],joint_req_s=raw["joint_req_s"],
                    decode_pass=raw["decode_pass"],length_caps=raw["cap_finish_branches"])
        errors=Counter(r["error"] for r in data["rows"] if r.get("error"))
        if stage=="A":
            out=dict(result,accuracy=raw["accuracy"],correct=raw["correct"],
                     v_http_p95_ms=raw["v_http_ms"]["p95"],v_http_p50_ms=raw["v_http_ms"]["p50"],
                     feedback_p95_ms=raw["feedback_host_ms"]["p95"],
                     first_correct=raw["generator_first_correct"],oracle_any_correct=raw["oracle_any_correct"],
                     verified_goodput=raw["verified_goodput"],verified=raw["verified"],
                     gpu_s_per_answer=raw["gpu_seconds_per_answer"],
                     v_calls=raw["v_calls"],v_inputs=raw["v_inputs"],v_tokens=raw["v_input_tokens"],
                     v_steps=raw["v_step_count"],discarded_tokens=raw["discarded_tokens"],
                     exposed_verified_calls=raw["v_started_while_same_request_generating"])
            more=dict(quality=task_quality(data["rows"]),errors=errors,
                      host_overlap=host_overlap(data,receipt))
        else:
            n_valid=sum(r.get("schema_pass",False) and within_slo(r) for r in data["rows"])
            free=raw["by_dataset"].get("freeform",{})
            structured=[r for r in data["rows"] if r["dataset"]!="freeform"]
            out=dict(result,schema_pass=raw["schema_pass"],valid_json=raw["valid_json"],
                     schema_offered=len(structured),function_pass=raw["function_pass"],
                     arguments_pass=raw["arguments_pass"],schema_joint=n_valid,
                     schema_goodput=n_valid/result["duration_s"],
                     free_tbt_p99_ms=free.get("tbt_ms",{}).get("p99"),
                     free_tpot_p95_ms=free.get("tpot_ms",{}).get("p95"),
                     free_decode_pass=free.get("decode_pass"),free_offered=free.get("offered"))
            more=dict(errors=errors)
        yield out,more


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for folder,stage in (("pdv","A"),("grammar","C")):
        paths=[]
        for path in sorted((a.root/folder).rglob("*.json.gz")):
            try:
                value=read(path)
            except (EOFError,json.JSONDecodeError):
                continue  # A concurrent benchmark may still be writing gzip.
            if {"summary","settings","rows","zero"}<=set(value) and "ready" in value["settings"]:
                paths.append(path)
        rows=list(run_rows(paths,a.root,stage))
        if not rows:
            continue
        metrics,details=zip(*rows,strict=True)
        with (a.out/f"{stage}_summary.csv").open("x",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
        write(a.out/f"{stage}_details.json",[
            dict(file=m["file"],**detail) for m,detail in zip(metrics,details,strict=True)])


if __name__=="__main__":
    main()
