"""Collect actual quality, native timings and qualified evidence separately."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.evaluate import quality_pairs
from ..pdv_capacity_aware_placement.measure import sustained
from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_dense_motivation.collect import extract
from .trace_audit import account, distribution


def region(v):
    if v is None:
        return "NOT_MEASURED"
    if v<.2:
        return "V_LIGHT"
    if v<.4:
        return "INTERMEDIATE_LOW"
    if v<=.6:
        return "BALANCED"
    if v<=.8:
        return "INTERMEDIATE_HIGH"
    return "V_DOMINATED"


def raw(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def online(path,data,root):
    m=extract(path,root)
    if not m:
        return None
    a=data["settings"]
    has_v=not a.get("self_consistency") and a["algorithm"]!="cot"
    policy={k:a.get(k) for k in ("algorithm","width","rounds","fanout","verify_every",
        "max_tokens","step_tokens","semantic_steps","thinking","temperature","top_p",
        "bon_fraction","terminal_every","self_consistency","think_mode","think_forced_decision",
        "v_max_tokens","v_context","request_timeout","seed","api_terminal_stop","weighted_vote")}
    token_contract=sha256(json.dumps([policy,m["generator_rev"],m["verifier_rev"]],
                                          sort_keys=True).encode()).hexdigest()
    trajectories=[x for r in data["rows"] if (x:=account(r))]
    exposed={}
    for key in {k for x in trajectories for k in x["critical"]}:
        exposed[key]=mean(x["critical"].get(key,0.) for x in trajectories)
    denominator=sum(exposed.values())
    vs=sum(v for k,v in exposed.items() if k.startswith("v_"))
    share=vs/denominator if denominator else None
    quality=defaultdict(list)
    for r in data["rows"]:
        quality[r["prompt_sha256"]].append(int(r.get("correct",False) and r.get("status")=="OK"))
    verifications=[v for r in data["rows"] for v in r.get("verifications",())]
    purposes=Counter(r.get("error","").split(":",1)[0] for r in data["rows"] if r["status"]!="OK")
    last=max(r["done"] for r in data["rows"])
    span=last-data["zero"]
    gpusecs=span*len(m["gpus"])
    deadline={}
    for t in (30,60,120,180):
        eligible=[r for r in data["rows"] if r["status"]=="OK" and r["final_ms"]<=t*1000.
                  and (r.get("verified") or not has_v)]
        deadline[str(t)]=dict(n=len(eligible),correct=sum(r.get("correct",False) for r in eligible),
            completed_or_verified_goodput=len(eligible)/span,
            correct_completion_goodput=sum(r.get("correct",False) for r in eligible)/span,
            cohort_gpu_s_per_qualified_correct=(gpusecs/sum(r.get("correct",False) for r in eligible)
                if any(r.get("correct",False) for r in eligible) else None))
    return dict(scope="MEASURED_NATIVE_ONLINE_HOST_TRACE",path=str(path.relative_to(root)),sha256=sha(path),
        experiment=path.relative_to(root).parts[0],case=path.parent.name,arm=path.name.removesuffix(".json.gz"),
        generator_revision=m["generator_rev"],verifier_revision=m["verifier_rev"],settings=a,
        offered=len(data["rows"]),unique_problems=len(quality),complete=m["complete"],verified=m["verified"],
        valid_verifier_run=has_v,accuracy=m["accuracy"],correct=m["correct"],trace_key=m["trace_key"],
        arrival_input_key=m["arrival_input_key"],policy_key=token_contract,policy=policy,
        manifest_sha256=data["manifest_sha256"],dataset=m["dataset"],physical_gpus=m["gpus"],layout=m["layout"],
        qps=m["qps"],realized_qps=m["realized_qps"],bootstrap_unit="normalized prompt",
        qualified=m["warm"]["qualified"] and m["warm"]["shape_jit_qualified"],warm=m["warm"],
        ttft_ms=m["ttft_ms"],tpot_ms=m["tpot_ms"],tbt_ms=m["tbt_ms"],final_ms=m["final_ms"],
        duration_s=span,exact_problem_accuracy={k:mean(v) for k,v in quality.items()},
        completed_answers_s=m["complete"]/span,correct_answers_s=m["correct"]/span,
        cohort_gpu_s_per_completed=gpusecs/m["complete"] if m["complete"] else None,
        cohort_gpu_s_per_correct=gpusecs/m["correct"] if m["correct"] else None,
        phase_exposed_s=exposed,host_v_share=share,host_regime=region(share),physical_share=None,
        native=m["native"],nixl=m["nixl"],startup_epoch=m["startup_epoch"],
        deadline=deadline,interactive=m["interactive"],failed_reasons=purposes,
        sustained=sustained(data,expect_v=has_v),
        v_logical_groups=len(verifications),v_candidate_calls=sum(len(v.get("branches",())) for v in verifications),
        v_cap_candidates=sum(v.get("v_finish_reasons",{}).get("length",0) for v in verifications),
        observed_distinct_v_primary_http_ids=len({v["server_id"] for v in verifications if v.get("server_id")}),
        v_coalesced_logical_groups=sum(v.get("coalesced_requests",1)>1 for v in verifications),
        v_coalescer_wait_ms=distribution([1000*(v["v_submit"]-v["v_enqueue"])
                                         for v in verifications if "v_submit" in v and "v_enqueue" in v]),
        g_cap_candidates=sum(b.get("finish_reason")=="length" for r in data["rows"] for b in r["branches"]),
        v_native_verdicts=sum(sum(bool(t) for t in v.get("v_decision_counts",())) for v in verifications),
        v_binary_fallbacks=sum(v.get("v_binary_fallbacks",0) for v in verifications),
        v_api_think_boundary=sum(v.get("v_api_think_boundary",0) for v in verifications),
        critical_mean_feedback_s=mean(x["feedback_host_s"] for x in trajectories) if trajectories else None,
        summed_work={k:distribution([x[k] for x in trajectories]) for k in
            ("d_output_tokens","v_input_tokens","v_output_tokens","v_verdict_input_tokens","v_candidates",
             "v_groups","v_http_calls","all_rpc_overlap_or_nonexposed_s","cross_role_overlap_s")},
        critique_tokens=distribution([n for x in trajectories for n in x["v_critique_lengths"]]),
        scope_limit="Exposed Host path, never kernel time. Complete-request means exclude failures. "
                    "Quality and deadline outcome count all offered requests.")


def pair(c,b):
    x,y=c["exact_problem_accuracy"],b["exact_problem_accuracy"]
    return quality_pairs({k:x[k]-y[k] for k in x.keys()&y.keys()})


def process(path,data,root):
    att=[g["wall_s"] if "wall_s" in g else g["end"]-g["start"] for g in data["groups"]]
    return dict(scope=data["scope"],path=str(path.relative_to(root)),sha256=sha(path),
                revision=data["revision"],verifier=data.get("verifier","genprm"),
                mode=data.get("mode","model_card_single_pass"),budget=data["budget"],
                manifest_sha256=data["manifest_sha256"],summary=data["summary"],fixed_wall_s=att,
                fixed_total_wall_s=sum(att),rows=data["rows"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    runs=[]
    fixed=[]
    replay=[]
    errors=[]
    for path in sorted(a.root.glob("*/*/*.json.gz")):
        if path.name.endswith(".log.gz"):
            continue
        try:
            x=raw(path)
            if x.get("scope") in ("NATIVE_FIXED_PROCESSBENCH_QUALITY_ONLY","NATIVE_FIXED_GENPRM_MODEL_CARD_SINGLE_PASS"):
                fixed.append(process(path,x,a.root))
            elif x.get("scope")=="MEASURED_NATIVE_CONTROLLED_REPLAY_NATURAL_VERIFIER":
                replay.append(dict(scope=x["scope"],path=str(path.relative_to(a.root)),sha256=sha(path),
                         source_sha256=x["source_sha256"],summary=x["summary"],settings=x["settings"],
                         caveat=x["caveat"]))
            elif "settings" in x and x.get("rows"):
                q=online(path,x,a.root)
                if q:
                    runs.append(q)
        except (KeyError,ValueError,EOFError,gzip.BadGzipFile) as e:
            errors.append(dict(path=str(path),error=f"{type(e).__name__}: {e}"))
    device=[]
    for pth in sorted(a.root.glob("*/result.json")):
        data=json.loads(pth.read_text())
        if "observer_qualification" in data:
            device.append(dict(result=str(pth),sha256=sha(pth),**data))
    for d in device:
        path=Path(d["arms"][1]["source"]).relative_to(a.root)
        for r in runs:
            if r["path"]==str(path) and r["sha256"]==d["arms"][1]["sha256"]:
                r.update(physical_share=d["qualified_v_service_share"],
                         physical_regime=region(d["qualified_v_service_share"]),device_receipt=d["result"])
    save(a.out,dict(runs=runs,fixed=fixed,device=device,replay=replay,parse_errors=errors))
    with a.out.with_suffix(".csv").open("x") as f:
        w=csv.writer(f)
        w.writerow(["case","arm","offered","verified","correct","qps","final_p95_ms","host_v_share",
                    "physical_v_share","quality_warm_jit_qualified","trace_sha256"])
        for x in runs:
            w.writerow([x["experiment"],x["arm"],x["offered"],x["verified"],x["correct"],x["qps"],
                        x["final_ms"]["p95"],x["host_v_share"],x["physical_share"],x["qualified"],x["sha256"]])
    print(f"{len(runs)} Native runs, {len(fixed)} fixed controls, {len(device)} device receipts, {len(errors)} parse errors.")


if __name__=="__main__":
    main()
