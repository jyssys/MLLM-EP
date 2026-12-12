"""Rescore fixed online outcomes without changing scheduling actions."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO


def score(raw, outcomes):
    for trial in outcomes:
        if trial.get("evidence")!="LOCKED_HELDOUT_ONLINE":
            continue
        measurement = read(raw/trial["source"])
        data=[]; caps=[]; normal=[]
        for r in measurement["rows"]:
            m=bench.request_metrics(r)
            data.append((m["ttft_ms"],m["tpot_ms"],m["e2e_ms"],bench.percentile(m["positive_delivery_gaps_ms"],.95)))
            caps.append(r["expected_output_tokens"])
            normal.append(r["status"]=="OK")
        values=np.asarray(data,dtype=float)
        complete=np.asarray(normal,dtype=bool)
        run_summary=measurement["summary"]
        for ttft,tpot,burst in product((1000,2000,5000),(10,20,33,50),(50,100,150,250)):
            gate=SLO(ttft_ms=ttft,tpot_ms=tpot,burst_ms=burst)
            passed=int(gate.pass_vector(values,caps,complete).sum())
            attainment=passed/len(data)
            if (ttft,tpot,burst)==(5000,33,150) and passed!=run_summary["slo_count"]:
                raise ValueError(f"Base SLO recompute differs in {trial['arm']}.")
            yield dict(run=trial["arm"],scenario=trial["scenario"],tag=trial["tag"],
                       scope="OFFLINE_SLO_SENSITIVITY",ttft_ms=ttft,tpot_ms=tpot,burst_ms=burst,
                       offered=len(data),completed=int(complete.sum()),passed=passed,attainment=attainment,
                       goodput=passed/run_summary["first_arrival_to_drain_s"],
                       eligible85=attainment>=.85,eligible90=attainment>=.90,eligible95=attainment>=.95)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--outcomes",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    records=list(score(a.raw,read(a.outcomes)))
    csv_write(a.out,records or [dict(scope="UNMEASURED")])


if __name__=="__main__":
    main()
