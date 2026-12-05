"""Summarize placements at fixed workload and budget without inventing eligible winners."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .probe import write


def available_mean(values):
    present=[v for v in values if v is not None]
    return mean(present) if present else None


def compare(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if (r["scope"]!="MEASURED_ONLINE_SCREEN" or r["edges"] or
                r["v_pinned"] is not None or r["append_local"] or
                r["path"].startswith(("prof_","native_tune","scale8_cap","think_memory4_"))):
            continue
        k=tuple(r[x] for x in ("dataset","search","model","verifier","gpu_budget","qps","offered","semantic_steps",
                               "verifier_snapshot","manifest_sha256","search_contract","warm_count","evaluation_family"))
        groups[k][r["layout"]].append(r)
    out=[]
    for k,layouts in sorted(groups.items()):
        if len(layouts)<2:
            continue
        traces=set.intersection(*({r["trace_sha256"] for r in rs} for rs in layouts.values()))
        if not traces:
            continue
        arms=[]
        for layout,pack in sorted(layouts.items()):
            pack=[r for r in pack if r["trace_sha256"] in traces]
            item=dict(layout=layout,files=[r["path"] for r in pack],
                      independent_starts=len({r["server_started_epoch"] for r in pack}),
                      decode_counts=[[r["decode_offered"],r["offered"]] for r in pack],
                      pass_strict_decode_all_starts=all(r["decode_rate"]>=.95 for r in pack))
            for field in ("final_p95_ms","ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","verified_gp",
                          "noninteractive_verified_gp","accuracy","duration_s"):
                item[field]=available_mean(r[field] for r in pack)
            item["i_alg"]=available_mean(r["characterization"]["v_scorings_per_generated_token"] for r in pack)
            item["gpu_seconds_per_correct"]=mean(k[4]*r["duration_s"]/(r["offered"]*r["accuracy"])
                                                  for r in pack if r["accuracy"]>0.) if item["accuracy"] else None
            arms.append(item)
        strict=[r for r in arms if r["pass_strict_decode_all_starts"] and r["verified_gp"]>0]
        order=lambda x,field:max(x,key=lambda r:r[field])["layout"] if x else None
        out.append(dict(key=k,placements=arms,trace_sha256=sorted(traces),
                        strict_best_by_verified_goodput=order(strict,"verified_gp"),
                        fastest_final_p95=min(arms,key=lambda r:r["final_p95_ms"]
                                              if r["final_p95_ms"] is not None else float("inf"))["layout"],
                        noninteractive_best=order(arms,"noninteractive_verified_gp")))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    write(a.out,dict(groups=compare(json.loads(a.runs.read_text())),
        limitation="Strict best requires Decode and positive verified throughput. Pairwise quality and relative tail tests remain separate."))


if __name__=="__main__":
    main()
