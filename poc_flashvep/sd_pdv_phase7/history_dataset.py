"""Extract contract-matched historical requests without token text or test labels."""

import argparse
from collections import Counter
import math
from pathlib import Path
from time import time

from .candidate_registry import native_layout, physical_plan
from .common import digest, fingerprint, origin, read, write
from ..sd_pdv_motivation_discovery.config import DRAFTS, SLO, TARGET_REPO


VERSION = {"vllm": "0.32.0+cu129", "torch": "2.13.0+cu129", "nixl": "1.4.1"}
DOMAINS = ("long_qa","long_summary","code_completion","conversation_summary","math","chat","other")


def percentile(values, q):
    vals=sorted(values)
    if not vals:
        return None
    i=(len(vals)-1)*q
    lo,hi=math.floor(i),math.ceil(i)
    return vals[lo]+(i-lo)*(vals[hi]-vals[lo])


def summarize_inputs(rows, n, rate, arrival, arrival_window=None):
    if len(rows)!=n or n<2 or rate<=0:
        raise ValueError("Input rows must match the registered arrival contract.")
    lengths=[r["input_tokens"] for r in rows]
    caps=[r["cap"] for r in rows]
    domain=Counter(r["domain"] for r in rows)
    return dict(n=n, qps=rate, arrival=arrival,
                arrival_window_s=arrival_window if arrival_window is not None else (n-1)/rate,
                input_mean=sum(lengths)/n,input_p50=percentile(lengths,.5),
                input_p95=percentile(lengths,.95), context_max=max(x+y for x,y in zip(lengths,caps,strict=True)),
                cap_mean=sum(caps)/n,cap_p50=percentile(caps,.5),cap_p95=percentile(caps,.95),
                natural=sum(bool(r["natural"]) for r in rows)/n,
                domain=[domain[k]/n for k in DOMAINS])


def arrival_features(arrivals):
    """Use scheduled arrivals only, never delays from a running server."""
    gaps=[b-a for a,b in zip(arrivals,arrivals[1:])]
    if not gaps or min(gaps)<0:
        raise ValueError("The scheduled trace is not an ordered arrival sequence.")
    mean=sum(gaps)/len(gaps)
    variance=sum((gap-mean)**2 for gap in gaps)/len(gaps)
    n8=[arrivals[i+8]-arrivals[i] for i in range(max(0,len(arrivals)-8))]
    return dict(interarrival_cv=math.sqrt(variance)/max(mean,1e-9),
                interarrival_p95_ratio=percentile(gaps,.95)/max(mean,1e-9),
                burst8=float(8*mean/max(percentile(n8,.1),1e-9)) if n8 else 1.)


def input_row(item, is_bank=False):
    if is_bank:
        return dict(input_tokens=len(item["prompt"]),cap=item["output_tokens"],
                    natural=item["natural"], domain=domain_name(item.get("domain")))
    return dict(input_tokens=item["input_tokens"],cap=item["expected_output_tokens"],
                natural=item["natural"], domain=domain_name(item.get("domain")))


def domain_name(value):
    return value if value in DOMAINS else "other"


def validate_profile(plan):
    if (tuple(plan["target"])!=TARGET_REPO or plan.get("runner")!="v2"
            or any(plan.get("versions",{}).get(k)!=v for k,v in VERSION.items())):
        raise ValueError("Model or runtime version does not match.")
    method=plan["method"]
    if method!="ar" and tuple(plan.get("draft") or ())!=DRAFTS.get(method):
        raise ValueError("Draft revision does not match.")
    if plan.get("apc") or plan.get("graph")!="FULL_AND_PIECEWISE" or not plan.get("producer_spec"):
        raise ValueError("APC, graph, or Prefill contract does not match.")
    if any(w.get("env",{}).get("VLLM_BATCH_INVARIANT")=="1" for w in plan["servers"]):
        raise ValueError("Batch-invariant controls are separate from serving history.")
    if (plan.get("batch_tokens"),plan.get("sequence_cap"),plan.get("kv_gib"))!=(8192,32,24):
        raise ValueError("KV or batch tuning differs from the main deployment contract.")


def accepted_stats(row):
    a=row.get("speculative_decoding")
    if not a:
        return None
    rounds=a.get("num_spec_steps",0)
    drafted=a.get("num_draft_tokens",0)
    accepted=a.get("num_accepted_draft_tokens",0)
    hist=a.get("acceptance_histogram") or []
    if not (rounds>0 and drafted>=accepted>=0 and sum(hist)==rounds
            and sum(i*c for i,c in enumerate(hist))==accepted):
        return None
    return [rounds,drafted,accepted,hist]


def observation(data, plan, layout, src, domains=None, *, evaluation=False):
    from ..pd_prefill_acceleration_composability.benchmark import request_metrics

    if not data.get("summary") or not data.get("rows"):
        raise ValueError("No online request summary.")
    if data.get("profile") or data.get("correctness_only") or data.get("part") not in (None,0):
        raise ValueError("Observer and exactness cohorts cannot train the serving model.")
    online={"NATIVE_ONLINE_MEASURED","CUSTOM_ONLINE_MEASURED"}
    if evaluation:
        # An actual offered cohort can contain incomplete requests. Keep
        # those rows in evaluation without using them as qualified history.
        online.add("INCOMPLETE_ONLINE_ATTEMPT")
    if data.get("status") not in online:
        raise ValueError("The served cohort does not use the requested runtime.")
    if data.get("slo")!=SLO:
        raise ValueError("SLO contract does not match.")
    if (plan["method"],plan["k"],layout.name)!=(data["method"],data["k"],data["layout"]):
        raise ValueError("Plan and serving metadata do not match.")
    if data["arrival"] not in ("poisson","constant","bursty"):
        raise ValueError("Unregistered arrivals.")
    source_rows=data["rows"]
    zero=data["zero"]
    relative=[r["scheduled"]-zero for r in source_rows]
    if any(b<a for a,b in zip(relative,relative[1:])):
        raise ValueError("Expected ordered open-loop receipts.")
    window=relative[-1]-relative[0]
    inputs=[input_row(r) for r in source_rows]
    if domains:
        for item,r in zip(inputs,source_rows,strict=True):
            if item["domain"]=="other":
                item["domain"]=domain_name(domains.get(r["prompt_sha256"]))
    xs=summarize_inputs(inputs,len(inputs),data["qps"],data["arrival"],window)|arrival_features(relative)
    rows=[]
    for i,(meta,r) in enumerate(zip(inputs,source_rows,strict=True)):
        ok=r["status"]=="OK"
        vals=[None]*4
        if ok:
            m=request_metrics(r)
            vals=[m["ttft_ms"],m["tpot_ms"],m["e2e_ms"],percentile(m["positive_delivery_gaps_ms"],.95)]
        rows.append([meta["input_tokens"],meta["cap"],meta["natural"],meta["domain"],float(relative[i]),
                     len(r["output_ids"]),ok,vals,accepted_stats(r),r["prompt_sha256"]])
    return dict(path=str(src),manifest_sha256=data["manifest_sha256"],
                prompt_set_hash=fingerprint([r["prompt_sha256"] for r in source_rows]),
                scenario=fingerprint([data["workload"],data["qps"],layout.budget,data["arrival"],
                                      data["arrival_seed"],data["manifest_sha256"],len(rows)]),
                name=Path(src).parents[1].name,workload=data["workload"],method=data["method"],k=data["k"],
                layout=layout.name,budget=layout.budget,
                epoch=plan["start_epoch"],eligible_online=data["status"]!="INCOMPLETE_ONLINE_ATTEMPT",
                features=xs,rows=rows,
                summary={k:data["summary"].get(k) for k in (
                    "completed","offered","slo_count","slo_attainment","slo_req_s","output_tok_s",
                    "first_arrival_to_drain_s","ttft_ms","tpot_ms","e2e_ms","inter_emission_ms",
                    "request_burst_p95_ms","committed_tokens")},
                arrival_seed=data["arrival_seed"])


def export_history(archive, canonical, raw, manifest, out, indexed_files=None, registry=()):
    entries=manifest["entries"]
    test_sources={v for b in entries if b["tier"]=="test" for v in b["sources"]}
    test_prompts={v for b in entries if b["tier"]=="test" for v in b["prompt_sha256"]}
    test_hashes={b["sha256"] for b in entries if b["tier"]=="test"}
    fit_hashes={b["sha256"] for b in entries if b["tier"]=="fit"}
    indexed_files = set(indexed_files or ())
    classes={c:[] for c in "ABC"}
    exclusions=Counter()
    metadata={}
    sources=set()
    held={(x["method"],x["k"],x["budget"],x["name"]) for x in registry
          if x["scope"]=="HOLD_RUNTIME_CORRECTNESS"}
    for root in (*archive,raw):
        for file in sorted((Path(root)/"runs").glob("*/*/0*_0.json")):
            name=file.parents[1].name
            if root==raw and not name.startswith(("b_dev","b_a_cal","b_histb","b_histc","b_train")):
                exclusions["Non-training plan prefix"]+=1
                continue
            if indexed_files and str(file) not in indexed_files:
                continue
            try:
                budget,plan=physical_plan(file.parent/"plan.json")
                label=native_layout(plan["layout"],budget)
                if (plan["method"],plan["k"],budget,label.name) in held:
                    raise ValueError("Known Greedy correctness HOLD.")
                if max(label.target_tp,label.p_tp)>2 and plan["method"]!="ar":
                    raise ValueError("TP4 and TP8 SD require a separate qualified arm.")
                validate_profile(plan)
                data=read(file)
                if data.get("manifest_sha256") in test_hashes:
                    raise RuntimeError(f"A held-out bank appears in training: {file}")
                observed=data.get("rows") or []
                if any((origin(r) in test_sources or r["prompt_sha256"] in test_prompts) for r in observed):
                    raise RuntimeError(f"A held-out source appears in training: {file}")
                if not observed or data.get("summary",{}).get("completed",0)==0:
                    raise ValueError("No completed request.")
                domains={}
                for pool in plan.get("pool",()):
                    if pool not in metadata:
                        pool_path=Path(pool)
                        metadata[pool]=({r["prompt_sha256"]:r.get("domain") for r in
                                         read(pool_path)["rows"]} if pool_path.is_file() else {})
                    domains.update(metadata[pool])
                row=observation(data,plan,label,file,domains)
                if row["manifest_sha256"] in fit_hashes:
                    group="C"
                elif name.startswith("b_histc"):
                    raise RuntimeError(f"History C run has an unregistered bank: {file}")
                elif name.startswith("b_a_cal") or (row["workload"]!="w6" and
                      name.startswith("b_train_low")):
                    group="A"
                else:
                    group="B"
                row["history"]=group
                row["allow_slo_supervision"]=canonical or group!="A" or data["qps"]<=1.
                classes[group].append(row)
                sources.add(str(file))
            except (FileNotFoundError,ValueError,KeyError,TypeError,AttributeError) as exc:
                exclusions[str(exc).split(":")[0]]+=1
    for key,rows in classes.items():
        write(out/f"history_{key}.json",rows,compact=True)
    write(out/"history_receipt.json",dict(
        epoch=time(), cohorts={key:len(rows) for key,rows in classes.items()},
        offered={key:sum(r["features"]["n"] for r in rows) for key,rows in classes.items()},
        exclusions=dict(exclusions), source_count=len(sources),
        guards=["Verified model and runtime pins", "APC off and matched KV/graph policy",
                "Exclude rejected observer data", "No holdout source, bank or prompt in history."]))
    print("Historical serving cohorts:",{k:len(v) for k,v in classes.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,action="append",default=[])
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort-index",type=Path)
    p.add_argument("--registry",type=Path)
    a=p.parse_args()
    export_history(a.archive,False,a.raw,read(a.split),a.out,
                   a.cohort_index.read_text().splitlines() if a.cohort_index else None,
                   read(a.registry) if a.registry else ())


if __name__=="__main__":
    main()
