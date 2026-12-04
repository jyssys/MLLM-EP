"""Recompute native serving receipts and request-paired QA gates."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.bench import summarize
from ..pd_tts_salience_workload_reduction.quality import load_gzip, paired_ci, qa_pair
from ..pd_tts_salience_workload_reduction.serve import sha,write


def paired_quality(ref,candidate,manifest):
    ref_rows=ref["rows"]
    rows=candidate["rows"]
    truth={r["id"]:r for r in manifest["rows"]}
    key=lambda r:(r["id"],r["prompt_sha256"])
    if [key(r) for r in ref_rows]!=[key(r) for r in rows]:
        raise ValueError("Paired requests or prompt hashes differ")
    result=[]
    for a,b in zip(ref_rows,rows,strict=True):
        doc=truth[a["id"]]
        if doc["prompt_sha256"]!=a["prompt_sha256"]:
            raise ValueError("Reference manifest does not match the request")
        gold=doc["answer"]
        if isinstance(gold,str):
            gold=[gold]
        stats=[]
        for r in (a,b):
            br=r.get("branches",[])
            pred=br[0]["text"] if br and r["status"]=="OK" else ""
            metrics=[qa_pair(pred,g) for g in gold]
            stats.append((max(z[0] for z in metrics),max(z[1] for z in metrics)))
        aa,bb=stats
        ba,bc=a["branches"],b["branches"]
        result.append(dict(id=a["id"],task=doc["task"],input_tokens=a["input_tokens"],
                           ref_f1=aa[0],candidate_f1=bb[0],delta_f1=bb[0]-aa[0],
                           ref_em=aa[1],candidate_em=bb[1],
                           exact=bool(ba and bc and ba[0]["token_ids"]==bc[0]["token_ids"]),
                           baseline_capped=bool(ba and ba[0]["finish_reason"]=="length"),
                           candidate_capped=bool(bc and bc[0]["finish_reason"]=="length"),
                           both_completed=a["status"]==b["status"]=="OK"))
    def report(cohort):
        f=[r["delta_f1"] for r in cohort]
        return dict(n=len(cohort),both_completed=sum(r["both_completed"] for r in cohort),
                    exact_tokens=sum(r["exact"] for r in cohort),
                    f1_full=mean(r["ref_f1"] for r in cohort),
                    f1_candidate=mean(r["candidate_f1"] for r in cohort),
                    f1_delta=mean(f),delta_ci95=paired_ci(
                        [dict(task=r["task"],delta=r["delta_f1"]) for r in cohort]
                    ),
                    em_full=mean(r["ref_em"] for r in cohort),
                    em_candidate=mean(r["candidate_em"] for r in cohort),
                    full_capped=sum(r["baseline_capped"] for r in cohort),
                    candidate_capped=sum(r["candidate_capped"] for r in cohort))
    by_task={k:report([r for r in result if r["task"]==k])
             for k in sorted(set(r["task"] for r in result))}
    aggregate=report(result)
    aggregate["passes_predeclared_quality"]=(
        aggregate["both_completed"]==aggregate["n"]
        and aggregate["delta_ci95"][0]>=-.01
        and all(r["f1_delta"]>=-.05 for r in by_task.values())
    )
    return dict(total=aggregate,by_task=by_task,rows=result)


def qwen3_work(tokens):
    """Structural FLOP accounting. It excludes norms, launches and masks."""
    layers,d,w,h,q,k=36,4096,12288,128,32,8
    projection=2*d*(2*q+2*k)*h
    ffn=6*d*w
    attention=4*q*h*tokens*(tokens+1)//2
    return layers*(tokens*(projection+ffn)+attention),ffn


def serve_stats(value):
    s=summarize(value["rows"],value["zero"])
    if s!=value["summary"]:
        raise ValueError("Raw HTTP metric recomputation differs")
    r=value["rows"]
    paths=Counter(y["path"] for y in r)
    bg=value.get("background",[])
    reuse=sum(y.get("reused_d_tokens",0) for y in r)
    payload=sum(y["input_tokens"] for y in r)
    mapping=Counter(y.get("id","") for y in bg)
    served=sum(y.get("reused_d_tokens",0)>0 for y in r)
    arrived_attempted=len(mapping)
    total_work=0
    applied_plan=0
    layers=value.get("args",{}).get("accounting_layers")
    for request in r:
        work,row=qwen3_work(request["input_tokens"])
        total_work+=work
        if layers:
            applied_plan+=row*layers*request.get("skip_rows",0)
    submit_gap=[(x["p_phase"]["submit"]-x["scheduled"])*1000
                for x in r if "p_phase" in x and "submit" in x["p_phase"]]
    p_service=[(x["p_phase"]["ready"]-x["p_phase"]["submit"])*1000
               for x in r if "p_phase" in x and "ready" in x["p_phase"]]
    stages=dict(router_to_p_submit_p95_ms=percentile(submit_gap,.95),
                p_submit_to_ready_p95_ms=percentile(p_service,.95))
    return dict(**s,paths=dict(paths),stages=stages,attempted_requests=arrived_attempted,
                actual_prefix_reusers=served,prompt_token_count=payload,
                d_prefix_tokens_reused=reuse,prompt_token_fraction_reused=reuse/payload,
                quanta=len(bg),successful_quanta=sum(q.get("completed",False) for q in bg),
                aborted_quanta=sum(q.get("cancelled_on_p_claim",False) for q in bg),
                quanta_started_d_active=sum(q.get("d_active",0)>0 for q in bg),
                apc_resume_tokens=sum(q.get("resume_reused_tokens",0) for q in bg),
                tagged_resumes=sum(q.get("resume_reused_tokens",0)>0 for q in bg),
                declined_or_fallback=s["offered"]-served,
                d_background_http_ms=sum((q["end"]-q["start"])*1000 for q in bg if "end" in q),
                plan_only_analytic_flops_reduction=(applied_plan/total_work if layers else None))


def bootstrap_start_ratio(pairs):
    """Exact resampling for small N; this is not a request-level CI."""
    ratios=[x/y for x,y in pairs]
    if not ratios:
        return None
    if len(ratios)>6:
        raise ValueError("Exact bootstrap restricted to at most six starts")
    samples=[mean(a) for a in product(ratios,repeat=len(ratios))]
    return dict(n=len(ratios),mean_ratio=mean(ratios),
                ci95=[percentile(samples,.025),percentile(samples,.975)] if len(ratios)>=3 else None,
                per_start=ratios)


def flatten(v):
    return dict(offered=v["offered"],completed=v["completed"],failed=v["failed"],
                qps=v["offered_qps_realized"],p50_ttft_ms=v["ttft_ms"]["p50"],
                p95_ttft_ms=v["ttft_ms"]["p95"],p99_ttft_ms=v["ttft_ms"]["p99"],
                p95_tpot_ms=v["tpot_ms"]["p95"],p99_tbt_ms=v["tbt_ms"]["p99"],
                max_tbt_ms=v["tbt_ms"]["max"],decode_pass=v["decode_pass"],
                joint_pass=v["joint_pass"],joint_req_s=v["joint_req_s"],
                joint_output_tok_s=v["joint_output_tok_s"],output_tok_s=v["output_tok_s"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--quality",type=Path,nargs=3,metavar=("REF","CANDIDATE","MANIFEST"))
    p.add_argument("--series",type=Path,nargs="+")
    args=p.parse_args()
    if bool(args.quality)==bool(args.series):
        p.error("Choose a paired quality or a series calculation")
    if args.quality:
        a,b,m=args.quality
        result=paired_quality(load_gzip(a),load_gzip(b),json.loads(m.read_text()))
        result.update(receipts=[sha(f) for f in (a,b,m)])
        write(args.out,result)
        print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
    else:
        stats=[dict(path=str(f),sha256=sha(f),**serve_stats(load_gzip(f))) for f in args.series]
        write(args.out,stats)
        with args.out.with_suffix(".csv").open("w") as stream:
            keys=["path",*flatten(stats[0])]
            writer=csv.DictWriter(stream,fieldnames=keys)
            writer.writeheader()
            writer.writerows(dict(path=r["path"],**flatten(r)) for r in stats)


if __name__=="__main__":
    main()
