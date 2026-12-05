"""Measure native verifier service with fixed real-token batches and a profiler bracket."""
import argparse
import asyncio
import gzip
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
from time import monotonic, time

import aiohttp

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.profile_b import union, length
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import qstats
from ..pd_verification_disaggregation.verify import score


def load(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


async def invoke(url, path, http):
    async with http.post(url+"/"+path, timeout=40) as r:
        r.raise_for_status()
    return time()-monotonic()


def trace_pools(trace):
    examples = {}
    for r in trace["rows"]:
        for call in r["verifications"]:
            if "scores" not in call or "inputs" not in call:
                continue
            for seq, n in zip(call["inputs"], call["step_counts"], strict=True):
                examples.setdefault(tuple(seq), n)
    rows = sorted(examples.items(), key=lambda x: len(x[0]))
    if len(rows) < 64:
        raise ValueError("Require at least 64 distinct actual verification inputs.")
    buckets = {"short": rows[:64], "long": rows[-64:]}
    return buckets


async def batch_probe(a, config, pools):
    lane = next(l for l in config["lanes"] if l["role"]=="v")
    rng = Random(a.seed)
    jobs = [(name, n, rep, rng.sample(rows, n)) for name, rows in pools.items()
            for n in (1, 2, 4, 8, 16, 32) for rep in range(a.repeats)]
    rng.shuffle(jobs)
    runs = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as http:
        for name, n, _, rows in jobs[:12]:
            await score(http, lane, [s for s,_ in rows], [k for _,k in rows], {})
        for label in (("clean1", "profile", "clean2") if a.capture else ("clean",)):
            samples = []
            before = await metric_snapshot(http,[("v",lane["url"])])
            utc_offset = await invoke(lane["url"], "start_profile", http) if label=="profile" else None
            try:
                for bucket, batch, rep, rows in jobs:
                    note = dict(bucket=bucket, batch=batch, rep=rep)
                    await score(http, lane, [s for s,_ in rows], [k for _,k in rows], note)
                    samples.append(note)
            finally:
                if label=="profile":
                    await invoke(lane["url"], "stop_profile", http)
            after = await metric_snapshot(http,[("v",lane["url"])])
            runs.append(dict(label=label, utc_offset_s=utc_offset, samples=samples, before=before, after=after))
    return runs


def physical(db, receipt, data):
    con = sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True)
    epoch = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    workers = {x["pid"] for x in receipt["active_gpu_processes"]}
    ids = {g for g, pid in con.execute("SELECT globalPid,pid FROM PROCESSES") if pid in workers}
    events = [(x, y) for x,y,pid in con.execute(
        "SELECT start,end,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start") if pid in ids]
    if not events:
        raise ValueError("No physical GPU intervals match the process receipt.")
    profile = next(r for r in data["runs"] if r["label"]=="profile")
    offset = profile["utc_offset_s"]
    now = lambda t: round((t+offset)*1e9)-epoch
    for x in profile["samples"]:
        lo, hi = now(x["v_submit"]), now(x["v_ready"])
        x["kernel_union_ms"] = length(union(events,lo,hi))/1e6
    stat = lambda samples: qstats([(e["v_ready"]-e["v_submit"])*1e3 for e in samples])
    groups = []
    for bucket in ("short","long"):
        for batch in (1,2,4,8,16,32):
            members = [r for r in profile["samples"] if r["bucket"]==bucket and r["batch"]==batch]
            clean = [r for run in data["runs"] if run["label"]!="profile" for r in run["samples"]
                     if r["bucket"]==bucket and r["batch"]==batch]
            c,p = stat(clean),stat(members)
            change = {k:p[k]/c[k]-1 for k in ("p50","p95")}
            groups.append(dict(bucket=bucket,batch=batch,clean_http_ms=c,profile_http_ms=p,change=change,
                               qualified=all(abs(x)<=.05 for x in change.values()),
                               kernel_union_ms=qstats([r["kernel_union_ms"] for r in members]),
                               mean_input_tokens=mean(k for r in members for k in r["input_tokens"])))
    return dict(evidence="MEASURED_MICROBENCHMARK", groups=groups, kernel_count=len(events),
                profile_time_epoch_ns=epoch, db_sha256=sha(db),
                interpretation="Only qualified per-cell physical costs support inference. HTTP costs are wall time.",
                sample_intervals=profile["samples"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("ready", "out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--decode-db", type=Path)
    p.add_argument("--probe-receipt",type=Path)
    p.add_argument("--capture",action="store_true")
    p.add_argument("--seed",type=int,default=416101)
    p.add_argument("--repeats",type=int,default=12)
    a = p.parse_args()
    ready = json.loads(a.ready.read_text())
    if a.decode_db:
        data = physical(a.decode_db, ready, json.loads(a.probe_receipt.read_text()))
    else:
        data = dict(evidence="MEASURED_MICROBENCHMARK", source_sha256=sha(a.source),
                    ready_sha256=sha(a.ready), seed=a.seed,
                    runs=asyncio.run(batch_probe(a,ready,trace_pools(load(a.source)))))
    write(a.out,data)


if __name__ == "__main__":
    main()
