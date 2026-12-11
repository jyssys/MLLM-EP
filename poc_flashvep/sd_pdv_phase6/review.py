"""Analyze only explicit Phase VI case pairs and device capture rosters."""

import argparse
from pathlib import Path
import traceback

from .account import examine, read
from .compare import compare
from .device import analyze
from .evidence import csv_out, dump
from .gates import cancellations, exact_arms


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
    failures, pair_summary, paired, correctness=[],[],[],[]

    def get(arm):
        if arm not in inputs:
            cohorts,rounds,errors=examine(use/arm,include_rounds=True)
            if not cohorts:
                raise ValueError("No complete active receipt.")
            f=a.out/(arm.replace("/","_")+"_host.json")
            dump(f,dict(cohorts=cohorts,rounds=rounds,errors=errors))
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
    dump(a.out/"correctness.json",correctness)
    dump(a.out/"analysis_failures.json",failures)


if __name__=="__main__":
    main()
