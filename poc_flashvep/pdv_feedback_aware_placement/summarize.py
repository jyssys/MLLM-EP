"""Extract comparable serving, workload, and phase counters from raw receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from ..pd_verification_disaggregation.run import good_decode, qstats
from .probe import load


SEARCH_FIELDS=("algorithm","temperature","width","fanout","rounds","step_tokens","max_tokens",
               "context","v_context","v_max_tokens","thinking","semantic_steps",
               "offset","sticky","lazy_v_token_budget","lazy_v_wait_ms","request_timeout","v_defer_d_active_ms",
               "think_forced_decision","v_feedback_priority","v_verdict_priority","terminal_every","v_salt")


def stats(values):
    return {**qstats(values), "max":max(values,default=None)}


def metrics_delta(data):
    parsed = {}
    for start, stop in zip(data["metrics_before"],data["metrics_after"],strict=True):
        def read(lines):
            out = {}
            for line in lines:
                m = re.fullmatch(r"([^ ]+)\s+([^ ]+)",line)
                if m:
                    key,value=m.groups()
                    try:
                        out[key]=float(value)
                    except ValueError:
                        pass
            return out
        a,b=read(start["lines"]),read(stop["lines"])
        counters={k:b[k]-a.get(k,0) for k in b if (
            k.split("{")[0].endswith(("_total","_sum","_count","_bucket")) or
            "nixl" in k or "kv_transfer" in k)}
        parsed[stop["url"]]=dict(role=stop["role"],counters=counters)
    return parsed


def longest_exposed(row):
    dag={x["id"]:x for x in row.get("dag",[])}
    if "answer" not in dag:
        return None
    contributions=dict(p=0.,d=0.,v=0.,host=0.)
    now=dag["answer"]
    while True:
        ms=(now["ended"]-now["started"])*1e3
        phase=now["phase"]
        if phase=="generation":
            p=(now["p_ready"]-now["p_submit"])*1e3 if "p_ready" in now else 0.
            contributions["p"]+=p
            contributions["d"]+=ms-p
        elif phase=="verification":
            contributions["v"]+=ms
        else:
            contributions["host"]+=ms
        if not now["parents"]:
            contributions["host"]+=(now["started"]-row["scheduled"])*1e3
            break
        parent=max((dag[p] for p in now["parents"]),key=lambda e:e["ended"])
        gap=(now["started"]-parent["ended"])*1e3
        if gap < -0.1:
            raise ValueError("A supposed DAG edge goes back in time.")
        contributions["host"]+=max(0,gap)
        now=parent
    return contributions


def characterize(data):
    rows=[r for r in data["rows"] if r["status"]=="OK"]
    vs=[x for r in rows for x in r["verifications"]]
    gs=[x for r in rows for x in r["generations"]]
    total_tokens=sum(len(b["token_ids"]) for r in rows for b in r["branches"])
    paths=[p for r in rows if (p:=longest_exposed(r)) is not None]
    live_v=[x for x in vs if "v_physical_http_calls" not in x]
    v_http={(x.get("server_id") or i) for i,x in enumerate(live_v) if "v_ready" in x}
    v_verdicts=sum("v_verdict_submit" in x for x in live_v)
    frozen_http=sum(x["v_physical_http_calls"] for x in vs if "v_physical_http_calls" in x)
    v_input_tokens=sum(sum(x["input_tokens"])+sum(x.get("v_verdict_input_tokens",[])) for x in vs)
    outputs=[len(b["token_ids"]) for r in rows for b in r["branches"]]
    ptrace=[(x["p_ready"]-x["p_submit"])*1e3 for x in gs if "p_ready" in x]
    gaps=[[b-a for branch in row["branches"] for a,b in zip(branch["times"],branch["times"][1:])
           if b>a] for row in rows]
    return dict(input_len=stats([r["input_tokens"] for r in rows]),
                output_len=stats([r.get("selected_tokens",0) for r in rows]),
                generated_tokens_per_request=stats([sum(len(b["token_ids"]) for b in r["branches"]) for r in rows]),
                discarded_tokens_per_request=stats([r.get("discarded_tokens",0) for r in rows]),
                generator_prompt_tokens_per_request=stats([sum(g["input_tokens"] for g in r["generations"])
                                                           for r in rows]),
                append_context_prompt_tokens_per_request=stats([
                    sum(g["input_tokens"] for g in r["generations"] if g.get("parent_branch")!="root")
                    for r in rows]),
                generation_tokens=total_tokens, generator_api_groups=len(gs),
                generator_api_emissions=sum(len(x["emissions"]) for x in gs),
                generator_total_input_tokens=sum(x["input_tokens"] for x in gs),
                generator_append_groups=sum(x.get("local_append",False) for x in gs),
                positive_gaps=sum(map(len,gaps)),
                long_gaps=sum(d>34. for window in gaps for d in window),
                gap_count_per_request=stats(list(map(len,gaps))),
                p_http_ms=stats(ptrace), step_length=stats(outputs),
                v_logical_calls=len(vs),v_http_invocations=len(v_http)+v_verdicts+frozen_http,
                v_candidate_scorings=sum(x["num_inputs"] for x in vs),
                v_step_scores=sum(sum(x["step_counts"]) for x in vs),
                v_input_tokens=v_input_tokens,
                v_output_tokens=sum(x.get("v_output_tokens",0) for x in vs),
                v_calls_per_request=len(vs)/len(rows) if rows else None,
                v_logical_calls_per_request=stats([len(r["verifications"]) for r in rows]),
                v_candidate_scorings_per_request=stats([sum(v["num_inputs"] for v in r["verifications"])
                                                        for r in rows]),
                v_input_tokens_per_request=stats([sum(sum(v["input_tokens"])+sum(v.get("v_verdict_input_tokens",[]))
                                                       for v in r["verifications"]) for r in rows]),
                v_output_tokens_per_request=stats([sum(v.get("v_output_tokens",0) for v in r["verifications"])
                                                    for r in rows]),
                v_scorings_per_generated_token=sum(x["num_inputs"] for x in vs)/total_tokens if total_tokens else None,
                v_input_per_generated_token=v_input_tokens/total_tokens if total_tokens else None,
                v_blocking_calls=sum(x.get("blocking",False) for x in vs),
                v_parse_invalid=sum(not n for x in vs for n in x.get("v_decision_counts", [])),
                v_censored=sum(x.get("v_finish_reasons",{}).get("length",0) for x in vs),
                v_rpc_ms=stats([(x["v_ready"]-x["v_submit"])*1e3 for x in vs]),
                v_score_delivery_after_reply_ms=stats([(x["ended"]-x["v_ready"])*1e3
                                                       for x in vs if "ended" in x]),
                v_coalescing_wait_ms=stats([(x["v_submit"]-x["v_enqueue"])*1e3
                                            for x in vs if "v_enqueue" in x]),
                v_gate_observations=sum("v_gate_wait_ms" in x for x in vs),
                v_gate_wait_ms=stats([x["v_gate_wait_ms"] for x in vs if "v_gate_wait_ms" in x]),
                v_gate_dispatched_while_d_active=sum(x.get("v_gate_dispatched_while_d_active",False) for x in vs),
                v_client_prepare_ms=stats([(x["v_submit"]-x["v_prepare"])*1e3 for x in vs]),
                d_to_v_client_request_bytes=sum(x.get("v_request_bytes",0) for x in vs),
                v_to_client_observed_bytes=sum(x.get("v_response_bytes",0) for x in vs),
                v_response_measured_logical_calls=sum("v_response_bytes" in x for x in vs),
                p_kv_metadata_bytes=sum(x.get("kv_descriptor_bytes",0) for x in gs),
                v_rpc_sum_ms=sum((x["v_ready"]-x["v_submit"])*1e3 for x in vs),
                rounds=stats([r.get("search_rounds",0) for r in rows]),
                final_caps=sum(r.get("selected_capped",False) for r in rows),
                generation_capped_branches=sum(b["finish_reason"]=="length" for r in rows for b in r["branches"]),
                failed_context_limits=sum(r["status"]!="OK" and "context" in r.get("error","").lower()
                                          for r in data["rows"]),
                requests_with_no_chosen_verifier_score=sum(not r["verified"] for r in rows),
                critical_path_ms={k:stats([p[k] for p in paths]) for k in ("p","d","v","host")},
                critical_path_mean_ms={k:mean(p[k] for p in paths) for k in ("p","d","v","host")} if paths else {},
                errors=[dict(id=r["id"],error=r.get("error")) for r in data["rows"] if r["status"]!="OK"])


def corrected_gate(data):
    valid=[r for r in data["rows"] if r["status"]=="OK"]
    passed=[r for r in valid if all(good_decode(b) for b in r["branches"])]
    v=[r for r in valid if r["verified"] and not any(
        not n for x in r["verifications"] for n in x.get("v_decision_counts",[]))]
    verified={id(r) for r in v}
    count=sum(id(r) in verified and r["correct"] and r["final_ms"]<=60000
              and min(b["times"][0] for b in r["branches"])<=5000 for r in passed)
    relaxed=sum(r["correct"] and r["final_ms"]<=120000 for r in v)
    duration=data["summary"]["duration_s"]
    return dict(qualified_verifications=len(v), decode_offered=sum(1 for _ in passed),
                verified_correct_joint=count, verified_gp=count/duration,
                noninteractive_verified_gp=relaxed/duration)


def ready_for(path, original):
    config=Path(original)
    if not config.is_file():
        config=path.parent/"ready.json"
    if not config.is_file():
        config=path.parent/"server/ready.json"
    return config


def native_sum(delta,name):
    return sum(value for lane in delta.values() for key,value in lane["counters"].items()
               if key.split("{")[0]==name)


def prompt_counts_before(data):
    return [dict(role=e["role"],url=e["url"],
                 prompt_tokens=sum(float(line.split(" ")[-1]) for line in e["lines"]
                                   if line.startswith("vllm:prompt_tokens_total{")))
            for e in data["metrics_before"]]


def worker_limits(ready):
    fields={"max_num_seqs":"--max-num-seqs","max_num_batched_tokens":"--max-num-batched-tokens",
            "kv_cache_bytes":"--kv-cache-memory-bytes"}
    result=[]
    for lane in ready["lanes"]:
        args=lane.get("cmd",[])
        values={k:int(args[args.index(flag)+1]) if flag in args else None for k,flag in fields.items()}
        result.append(dict(role=lane["role"],gpus=lane["gpu"],**values))
    return result


def trace_fingerprint(data):
    started=data["rows"][0]["scheduled"]
    planned=[round(r["scheduled"]-started,6) for r in data["rows"]]
    return hashlib.sha256(json.dumps(planned).encode()).hexdigest()


def gather(root):
    output=[]
    for path in sorted(root.rglob("*.json.gz")):
        try:
            data=load(path)
        except (OSError, EOFError, json.JSONDecodeError):
            continue
        if "settings" not in data or "summary" not in data or "ready" not in data["settings"]:
            continue
        ready=ready_for(path,data["settings"]["ready"])
        rec=json.loads(ready.read_text())
        x=data["summary"]
        scope=data["scope"]
        if any(s in ("invariant_left","invariant_right") for s in ready.parts):
            scope="CORRECTNESS_ONLY"
        elif path.parts[-2]=="llama_live_ctx4096" and not x["completed"]:
            scope="FAILED_EXECUTION"
        elif (path.name in ("profile.json.gz","preflight.json.gz","smoke.json.gz") or
              any(part.startswith("prof_jit_") for part in path.parts)):
            scope="DIAGNOSTIC"
            profile=path.parent/"profiler_summary.json"
            if path.name=="profile.json.gz" and profile.is_file():
                scope=json.loads(profile.read_text())["evidence"]
        args={"v_defer_d_active_ms":0,"think_forced_decision":False,
              "v_feedback_priority":False,"v_verdict_priority":False,"terminal_every":0,"v_salt":False}|data["settings"]
        by_gpu={}
        for app in rec["active_gpu_processes"]:
            by_gpu[app["uuid"]]=by_gpu.get(app["uuid"],0)+app["used_mib"]
        counter_delta=metrics_delta(data)
        collection=path.relative_to(root).parts[0]
        family=("replication_4gpu_confirm" if collection.startswith("scale_confirm4_") else
                "replication_4gpu_invariant" if collection.startswith("scale_invariant4_") else
                "invariant_performance" if collection.startswith("invariant_perf_") else
                "orm_domain_placement" if collection=="orm_placement2" else "main")
        item=dict(path=str(path.relative_to(root)),scope=scope, layout=",".join(rec["layout"]),
                  evaluation_family=family,
                  gpus=",".join(map(str,rec["requested_gpus"])), gpu_budget=len(rec["requested_gpus"]),
                  dataset=Path(args["manifest"]).stem, qps=args["qps"], model=Path(args["model"]).name,
                  verifier_snapshot=Path(args["prm"]).name, arrival_seed=args.get("arrival_seed"),
                  trace_sha256=trace_fingerprint(data),
                  warm_count=args.get("warm"),
                  manifest_sha256=data.get("manifest_sha256"),
                  frozen_source_sha256=data.get("source_sha256"),
                  warm_source_sha256=data.get("warm_source_sha256"),
                  search_contract=json.dumps({k:args.get(k) for k in SEARCH_FIELDS},sort_keys=True),
                  verifier=args.get("verifier","prm"), search=args["algorithm"], edges=args.get("edges"),
                  v_pinned=args.get("v_gpu"), append_local=args.get("append_local",False),
                  v_defer_d_active_ms=args.get("v_defer_d_active_ms",0),
                  semantic_steps=args.get("semantic_steps",False),
                  start_epoch=data["start_epoch"], server_started_epoch=rec["started_epoch"], **corrected_gate(data))
        k={f"{name}_{q}_ms":(metric,q)
           for name,metric in (("ttft","ttft_ms"),("tpot","tpot_ms"),("final","time_to_vote_ms"))
           for q in ("p50","p95","p99")}
        k.update(tbt_p95_ms=("tbt_ms","p95"),tbt_p99_ms=("tbt_ms","p99"),tbt_max_ms=("tbt_ms","max"),
                 feedback_p95_ms=("feedback_host_ms","p95"))
        item.update({n:x[group][q] for n,(group,q) in k.items()})
        item.update({n:x[n] for n in ("offered","completed","accuracy","duration_s","offered_qps_realized",
                                     "output_tokens","v_calls","v_inputs","v_input_tokens")})
        item.update(completed_per_second=x["completed"]/x["duration_s"],
                    output_tokens_per_second=x["output_tokens"]/x["duration_s"],
                    gpu_seconds_per_completed=item["gpu_budget"]*x["duration_s"]/x["completed"]
                        if x["completed"] else None,
                    gpu_seconds_per_correct=item["gpu_budget"]*x["duration_s"]/x["correct"]
                        if x["correct"] else None,
                    gpu_seconds_per_slo_correct=item["gpu_budget"]/item["verified_gp"]
                        if item["verified_gp"] else None)
        item.update(decode_rate=item["decode_offered"]/x["offered"],
                    eligible=item["decode_offered"]/x["offered"]>=.95 and item["verified_correct_joint"]>0,
                    characterization=characterize(data),
                    prompt_counts_before=prompt_counts_before(data),
                    worker_runtime_limits=worker_limits(rec),
                    resident_mib_max=max(by_gpu.values(),default=None),
                    nixl_seconds=native_sum(counter_delta,"vllm:nixl_xfer_time_seconds_sum"),
                    nixl_transfers=native_sum(counter_delta,"vllm:nixl_xfer_time_seconds_count"),
                    nixl_bytes=native_sum(counter_delta,"vllm:nixl_bytes_transferred_sum"),
                    engine_prompt_tokens=native_sum(counter_delta,"vllm:prompt_tokens_total"),
                    engine_prefix_hits=native_sum(counter_delta,"vllm:prefix_cache_hits_total"),
                    native_counter_delta=counter_delta, fixed_work=x.get("fixed_work"))
        output.append(item)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=gather(a.root)
    (a.out/"runs.json").write_text(json.dumps(rows,indent=1))
    drop={"characterization","native_counter_delta","fixed_work","prompt_counts_before","worker_runtime_limits"}
    with (a.out/"runs.csv").open("w",newline="") as f:
        table=[{k:v for k,v in r.items() if k not in drop} for r in rows]
        if table:
            w=csv.DictWriter(f,table[0])
            w.writeheader()
            w.writerows(table)


if __name__=="__main__":
    main()
