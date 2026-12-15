"""Sample read-only NVLink payload counters outside the serving processes."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess
from time import monotonic_ns

from ..sd_pdv_phase7.common import write


def counters(gpus):
    start=monotonic_ns()
    result=subprocess.run(["nvidia-smi","nvlink","-i",gpus,"-gt","d"],capture_output=True,
                          text=True,timeout=3,check=True)
    end=monotonic_ns()
    gpu=None
    data=defaultdict(dict)
    for line in result.stdout.splitlines():
        h=re.match(r"GPU (\d+):",line)
        if h:
            gpu=int(h[1])
        c=re.match(r"\s*Link (\d+): Data (Tx|Rx): (\d+) KiB",line)
        if c and gpu is not None:
            data[gpu][int(c[1]),c[2]]=int(c[3])*1024
    g=sorted(map(int,gpus.split(",")))
    if sorted(data)!=g or any(len(data[k])!=36 for k in g):
        raise ValueError("A counter snapshot did not have Tx/Rx for all 18 links on both GPUs")
    return dict(read_start_ns=start,read_end_ns=end,gpus={
        k:dict(tx_bytes=sum(b for (_,d),b in data[k].items() if d=="Tx"),
               rx_bytes=sum(b for (_,d),b in data[k].items() if d=="Rx")) for k in g})


def observe(gpus,out,argv):
    samples=[]
    errors=[]
    child=subprocess.Popen(argv)
    while child.poll() is None:
        try:
            samples.append(counters(gpus))
        except (subprocess.SubprocessError,ValueError,OSError) as exc:
            errors.append(str(exc))
            if len(errors)>=3:
                break
        try:
            child.wait(timeout=.24)
        except subprocess.TimeoutExpired:
            pass
    code=child.wait()
    write(out,dict(samples=samples,errors=errors,source="nvidia-smi nvlink -gt d",exit_code=code,
        scope="Physical NVLink payload counters, aggregated by GPU and sample. Not request-attributed."))
    return code


def window(receipt,cohort):
    rows=cohort["rows"]
    if not rows:
        return None
    low=min(round(x["scheduled"]*1e9) for x in rows)
    high=max(round(x["done"]*1e9) for x in rows)
    warmed_up=max((round(x["done"]*1e9) for x in cohort.get("warmups",()) if x.get("done")),default=0)
    before=[r for r in receipt["samples"] if r["read_end_ns"]<=low and r["read_start_ns"]>=warmed_up]
    after=[r for r in receipt["samples"] if r["read_start_ns"]>=high]
    full=bool(before and after)
    end_arrivals=max(round(x["scheduled"]*1e9) for x in rows)
    central=[r for r in receipt["samples"] if low+2e9<=r["read_start_ns"]<=r["read_end_ns"]<=end_arrivals-2e9]
    if not full and len(central)<2:
        return dict(status="UNMEASURED_NO_POST_WARMUP_BRACKET",scheduled_start_ns=low,complete_end_ns=high)
    a,b=(before[-1],after[0]) if full else (central[0],central[-1])
    tx=sum(b["gpus"][k]["tx_bytes"]-v["tx_bytes"] for k,v in a["gpus"].items())
    rx=sum(b["gpus"][k]["rx_bytes"]-v["rx_bytes"] for k,v in a["gpus"].items())
    if min(tx,rx)<0:
        return dict(status="UNMEASURED_COUNTER_RESET")
    seconds=((b["read_start_ns"]+b["read_end_ns"])-(a["read_start_ns"]+a["read_end_ns"]))/2e9
    core={}
    if len(central)>=2:
        u,v=central[0],central[-1]
        dt=((v["read_start_ns"]+v["read_end_ns"])-(u["read_start_ns"]+u["read_end_ns"]))/2e9
        core_tx=sum(v["gpus"][k]["tx_bytes"]-r["tx_bytes"] for k,r in u["gpus"].items())
        core_rx=sum(v["gpus"][k]["rx_bytes"]-r["rx_bytes"] for k,r in u["gpus"].items())
        if min(core_tx,core_rx)>=0:
            core=dict(core_seconds=dt,core_tx_bytes=core_tx,core_rx_bytes=core_rx,
                      core_tx_GB_s=core_tx/dt/1e9,core_rx_GB_s=core_rx/dt/1e9,
                      core_start_offset_ms=(u["read_start_ns"]-low)/1e6,
                      core_end_before_last_arrival_ms=(end_arrivals-v["read_end_ns"])/1e6)
    return dict(status="MEASURED_AGGREGATE_NVLINK" if full else "MEASURED_WINDOW_ONLY_NVLINK",
                tx_bytes=tx,rx_bytes=rx,duration_s=seconds,tx_GB_s=tx/seconds/1e9,rx_GB_s=rx/seconds/1e9,
                request_n=len(rows),before_slack_ms=(low-a["read_start_ns"])/1e6,
                after_slack_ms=(b["read_end_ns"]-high)/1e6,left_sample_start_ns=a["read_start_ns"],
                right_sample_end_ns=b["read_end_ns"],full_cohort_bracket=full,
                scheduled_start_ns=low,complete_end_ns=high,
                evidence="Aggregate physical link payload over the clean-cohort time bracket, not matched request bytes")|core


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("argv",nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=a.argv[1:] if a.argv and a.argv[0]=="--" else a.argv
    if not args:
        p.error("Specify the guarded benchmark command after --")
    raise SystemExit(observe(a.gpus,a.out,args))


if __name__=="__main__":
    main()
