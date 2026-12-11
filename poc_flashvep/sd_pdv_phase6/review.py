"""Analyze only explicit Phase VI case pairs and device capture rosters."""

import argparse
from collections import defaultdict
from pathlib import Path
import traceback

from .account import MS, examine, read
from .compare import compare, dist
from .device import analyze
from .evidence import csv_out, dump
from .gates import cancellations, exact_arms


def component_rows(identity, boundary, partitions):
    """Include zero contributions and report disjoint means, not additive tails."""
    total = sum(sum(p.values()) for p in partitions)
    if not partitions or total <= 0:
        return
    names = sorted({key for part in partitions for key in part})
    for name in [*names, "full_interval"]:
        times = [sum(p.values()) if name == "full_interval" else p.get(name, 0) for p in partitions]
        count = len(times)
        yield dict(**identity, boundary=boundary, component=name, observations=count,
                   nonzero=sum(t > 0 for t in times), mean_ms=sum(times) / count / MS,
                   fraction_of_pooled_interval=sum(times) / total,
                   **{k + "_ms": v for k, v in dist(t / MS for t in times).items()})


def latency_tables(cohorts, rounds):
    by_request = defaultdict(list)
    for row in rounds:
        if row["candidate_tokens"] > 0:
            by_request[row["req"]].append(row["components_ns"])
    for cohort in cohorts:
        identity = {k:cohort[k] for k in ("source", "method", "k", "layout", "workload", "qps")}
        identity["evidence"] = ("QUALIFIED_HOST_ACCOUNTING" if cohort["gate"]["valid_request_accounting"]
                                else "DIAGNOSTIC")
        rows = [row for row in cohort["rows"] if row.get("matched")]
        for name in ("ttft", "generation", "e2e"):
            yield from component_rows(identity, name, [row[name] for row in rows])
        yield from component_rows(identity, "engine_commit_to_commit_with_proposals",
                                  [p for row in rows for p in by_request[row["request"]]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cfg=read(a.cases)
    a.out.mkdir(parents=True)
    use=a.raw/"runs"
    inputs={}
    failures, pair_summary, paired, correctness, components=[],[],[],[],[]

    def get(arm):
        if arm not in inputs:
            cohorts,rounds,errors=examine(use/arm,include_rounds=True)
            if not cohorts:
                raise ValueError("No complete active receipt.")
            f=a.out/(arm.replace("/","_")+"_host.json")
            dump(f,dict(cohorts=cohorts,rounds=rounds,errors=errors))
            components.extend(latency_tables(cohorts,rounds))
            inputs[arm]=cohorts
        return inputs[arm]

    def failure(section, case, exc):
        failures.append(dict(section=section,case=case,type=type(exc).__name__,reason=str(exc)))
        traceback.print_exc(limit=3)

    for arm in cfg.get("host",()):
        try:
            get(arm)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failure("host",arm,exc)
    for case in cfg.get("pairs",()):
        try:
            pd,pv=(get(case[arm]) for arm in ("native","shared"))
            for x,y in zip(pd,pv,strict=True):
                summary,detail=compare(x,y)
                pair_summary.append(dict(case=case["name"],**summary))
                paired.extend(dict(case=case["name"],workload=x["workload"],qps=x["qps"],**r) for r in detail)
                print(case["name"],x["workload"],summary["observation"],summary["paired"],flush=True)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failure("pair",case,exc)
    for arm in cfg.get("physical",()):
        try:
            value=analyze(use/arm)
            dump(a.out/(arm.replace("/","_")+"_device.json"),value)
            print(arm,value["evidence"],flush=True)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failure("device",arm,exc)
    for case in cfg.get("exact",()):
        try:
            results=exact_arms(use/case["reference"],use/case["candidate"],case.get("part",1),
                               case.get("workloads",[]))
            correctness.extend(results)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failure("exact",case,exc)
    for arm in cfg.get("cancel",()):
        try:
            correctness.extend(cancellations(use/arm,1))
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failure("cancel",arm,exc)
    dump(a.out/"paired_comparisons.json",pair_summary)
    csv_out(a.out/"paired_requests.csv",paired)
    csv_out(a.out/"latency_components.csv",components)
    dump(a.out/"correctness.json",correctness)
    dump(a.out/"analysis_failures.json",failures)


if __name__=="__main__":
    main()
