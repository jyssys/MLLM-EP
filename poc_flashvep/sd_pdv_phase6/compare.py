"""Compare matched exposed times. Never add or subtract unpaired p95 values."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import median

from ..sd_pdv_motivation_discovery.serve import bench
from .account import MS, read


def cluster_interval(values, groups, draws=1800, seed=61211):
    if len(values)!=len(groups) or len(values)<2:
        return None
    clusters=defaultdict(list)
    for value,g in zip(values,groups,strict=True):
        clusters[g].append(value)
    if len(clusters)<2:
        return None
    pool=list(clusters.values())
    rng=random.Random(seed)
    samples=[median([x for group in rng.choices(pool,k=len(pool)) for x in group])
             for _ in range(draws)]
    return [bench.percentile(samples,.025),bench.percentile(samples,.975)]


def dist(values):
    return bench.quantiles(list(values))


def gpu_set(cohort):
    plan=read(Path(cohort["source"]).parent/"plan.json")
    return sorted({int(x) for worker in plan["servers"]
                   for x in [worker["gpu"],*worker.get("target_physical_gpus",()),
                             *([worker["draft_physical_gpu"]] if "draft_physical_gpu" in worker else [])]})


def latency_shares(partitions):
    sums=defaultdict(int)
    for p in partitions:
        for name,value in p.items():
            sums[name]+=value
    total=sum(sums.values())
    return {k:v/total for k,v in sums.items()} if total else {}


def tail_groups(rows):
    if not rows:
        return []
    midlo,midhi=(bench.percentile([p["e2e_ns"] for p in rows],level) for level in (.4,.6))
    tpot=bench.percentile([p["tpot_ms"] for p in rows if p.get("tpot_ms") is not None],.95)
    burst=bench.percentile([p["p95_burst_ms"] for p in rows if p["p95_burst_ms"] is not None],.95)
    groups={
        "middle_e2e_40_to_60_percentile":[p for p in rows if midlo<=p["e2e_ns"]<=midhi],
        "at_or_above_tpot_p95":[p for p in rows if tpot is not None and p.get("tpot_ms") is not None and
                               p["tpot_ms"]>=tpot],
        "at_or_above_request_burst_p95":[p for p in rows if burst is not None and
                                        p["p95_burst_ms"] is not None and p["p95_burst_ms"]>=burst],
        "slo_pass":[p for p in rows if not p["slo_failures"]],
        "slo_violation":[p for p in rows if p["slo_failures"]],
    }
    return [dict(group=name,n=len(members),e2e_ms=dist(p["e2e_ns"]/MS for p in members),
                 tpot_ms=dist(p["tpot_ms"] for p in members if p.get("tpot_ms") is not None),
                 request_burst_p95_ms=dist(p["p95_burst_ms"] for p in members if p["p95_burst_ms"] is not None),
                 pooled_e2e_component_fraction=latency_shares(p["e2e"] for p in members),
                 pooled_largest_gap_component_fraction=latency_shares(p["largest_burst_ns"] for p in members))
            for name,members in groups.items()]


def compare(pd, pv):
    keys=("method","k","workload","qps","prompt_order_sha256","arrival_sha256")
    if any(pd[k]!=pv[k] for k in keys) or gpu_set(pd)!=gpu_set(pv):
        raise ValueError("Matched comparison must use the same prompts, arrivals and physical GPUs.")
    rows, bursts, exact_bursts, a_tail, b_tail = [], [], [], [], []
    pair_count=0
    identical_output=0
    for a,b in zip(pd["rows"],pv["rows"],strict=True):
        if (a["id"],a["prompt_sha256"])!=(b["id"],b["prompt_sha256"]):
            raise ValueError("The paired ordinal does not identify the same prompt.")
        if not a.get("matched") or not b.get("matched"):
            continue
        pair_count+=1
        exact=a.get("output_sha256") is not None and a["output_sha256"]==b.get("output_sha256")
        identical_output+=int(exact)
        if "kv_exposed_ns" not in a or not b["remote_observed_calls"]:
            continue
        a_tail.append(a)
        b_tail.append(b)
        kv=a["kv_exposed_ns"]
        v=b["dv_remote_protocol_ns"]
        delay=b["e2e_ns"]-a["e2e_ns"]
        out=dict(id=a["id"],prompt_sha256=a["prompt_sha256"],input_tokens=a["input_tokens"],
            pd_output=a["output_tokens"],pv_output=b["output_tokens"],same_output=exact,
            kv_ms=kv/MS,
            kv_backend_ms=a.get("kv_backend_service_us",float("nan"))/1000.,
            kv_before_first_ms=a.get("exposed_kv_before_first_ns",0)/MS,
            kv_after_first_ms=a.get("exposed_kv_after_first_ns",0)/MS,
            kv_bytes=a.get("kv_bytes"),v_to_d_ms=b["v_to_d_exposed_ns"]/MS,
            d_to_v_ms=b["d_to_v_exposed_ns"]/MS,protocol_ms=v/MS,
            added_protocol_ms=(v-kv)/MS,paired_ratio=v/kv if kv else None,
            generation_protocol_fraction=b["dv_stream_protocol_ns"]/max(1,b["generation_ns"]),
            e2e_protocol_fraction=v/max(1,b["e2e_ns"]),
            draft_queue_ms=b["e2e"].get("draft_actor_queue",0)/MS,
            target_blocking_copy_or_prior_gpu_ms=b["e2e"].get("target_blocking_cpu_copy_or_prior_gpu",0)/MS,
            actor_staging_or_reply_decode_ms=b["dv_staging_unresolved_ns"]/MS,
            pd_e2e_ms=a["e2e_ns"]/MS,pv_e2e_ms=b["e2e_ns"]/MS,e2e_delta_ms=delay/MS,
            pd_slo=not a["slo_failures"],pv_slo=not b["slo_failures"],
            pv_rounds=b["rounds"],pv_verifications=b["engine_verify_rounds"],
            pv_feature_bytes=b.get("recurrent_v_to_d_feature_bytes"),
            pv_proposal_bytes=b.get("recurrent_d_to_v_proposal_bytes"),
            pv_init_feature_bytes=b.get("initial_draft_feature_bytes"),
            pd_accepted_rate=a.get("acceptance_receipt",{}).get("draft_acceptance_rate"),
            pv_accepted_rate=b.get("acceptance_receipt",{}).get("draft_acceptance_rate"),
            pv_protocol_ms_per_token=v/MS/max(1,b["output_tokens"]),
            pv_protocol_ms_per_remote_call=v/MS/b["rounds"] if b["rounds"] else None,
            pv_draft_calls_per_committed=b["rounds"]/max(1,b["output_tokens"]),
            pv_verifications_per_committed=b["engine_verify_rounds"]/max(1,b["output_tokens"]),
            pv_largest_burst_ms=sum(b["largest_burst_ns"].values())/MS)
        if "kv_backend_service_us" not in a:
            out["kv_backend_ms"]=None
        rows.append(out)
        if out["pd_slo"] and not out["pv_slo"]:
            bursts.append(b["largest_burst_ns"])
            if exact:
                exact_bursts.append(b["largest_burst_ns"])
    qualified=(pd["gate"]["valid_request_accounting"] and
               pv["gate"]["valid_request_accounting"] and len(rows)>=16
               and len(rows)==len(pd["rows"])==identical_output)
    summary={k:pd[k] for k in keys}
    summary.update(gpus=gpu_set(pd),pd_source=pd["source"],pv_source=pv["source"],
                   pd_gate=pd["gate"],pv_gate=pv["gate"],
                   observation="QUALIFIED_PAIRED_HOST" if qualified else "DIAGNOSTIC",
                   paired=len(rows),stream_matched=pair_count,identical_outputs=identical_output,
                   pd_slo_but_not_pv=len(bursts),
                   same_output_pd_slo_but_not_pv=len(exact_bursts),
                   strict_cycles_larger=sum(x["protocol_ms"]>x["kv_ms"] for x in rows))
    total_protocol_delta=sum(x["added_protocol_ms"] for x in rows)
    total_e2e_delta=sum(x["e2e_delta_ms"] for x in rows)
    summary.update(observed_paired_accounting=dict(protocol_minus_kv_ms=total_protocol_delta,
                   pv_minus_pd_e2e_ms=total_e2e_delta,
                   ratio_of_signed_sums=(total_protocol_delta/total_e2e_delta
                                         if abs(total_e2e_delta)>1e-9 else None),
                   boundary="Descriptive matched component delta, not a causal counterfactual."))
    for key in ("kv_ms","kv_backend_ms","kv_before_first_ms","kv_after_first_ms",
                "v_to_d_ms","d_to_v_ms","protocol_ms","added_protocol_ms",
                "paired_ratio","generation_protocol_fraction","e2e_protocol_fraction",
                "draft_queue_ms","actor_staging_or_reply_decode_ms","pv_output","e2e_delta_ms","pv_rounds",
                "target_blocking_copy_or_prior_gpu_ms","pd_accepted_rate","pv_accepted_rate",
                "pv_protocol_ms_per_token","pv_protocol_ms_per_remote_call","pv_draft_calls_per_committed",
                "pv_verifications_per_committed","kv_bytes","pv_feature_bytes","pv_proposal_bytes",
                "pv_init_feature_bytes"):
        summary[key]=dist(x[key] for x in rows if x[key] is not None)
    for key in ("paired_ratio","added_protocol_ms"):
        pairs=[(x[key],x["prompt_sha256"]) for x in rows if x[key] is not None]
        summary[key+"_median_ci95"]=cluster_interval([x for x,_ in pairs],[y for _,y in pairs])
    if bursts:
        summary["violating_largest_burst_interval_fraction"]=latency_shares(bursts)
    if exact_bursts:
        summary["same_output_violating_largest_burst_interval_fraction"]=latency_shares(exact_bursts)
    summary["request_tail_groups"]={pd["layout"]:tail_groups(a_tail),pv["layout"]:tail_groups(b_tail)}
    return summary,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pd",type=Path,required=True)
    p.add_argument("--pv",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    pd,pv=read(a.pd)["cohorts"],read(a.pv)["cohorts"]
    a.out.mkdir(parents=True)
    summaries,rows=[],[]
    for x,y in zip(pd,pv,strict=True):
        title=x["workload"]+":"+str(x["qps"])
        summary,detail=compare(x,y)
        summaries.append(summary)
        rows.extend(dict(cell=title,**r) for r in detail)
        print(title,summary["observation"],summary["paired"],
              "protocol / initial KV median",summary["paired_ratio"]["p50"],flush=True)
    with (a.out/"summary.json").open("x") as stream:
        json.dump(summaries,stream,indent=2,allow_nan=False)
    if rows:
        with (a.out/"paired_requests.csv").open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
