"""Export compact, hash-checked request facts for the large native traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import isclose
from pathlib import Path

from ..pdv_dense_motivation.collect import partition_rows
from .demand import qualified
from .measure import clean_verified, good_decode, stats
from .optimizer import sha


def project(raw, index):
    valid, verified = partition_rows(raw)
    checked = {r["id"] for r in verified}
    zero = raw["zero"]
    records = []
    for r in raw["rows"]:
        ok = r["status"] == "OK"
        done = clean_verified(r, index["expect_v"])
        decode = ok and all(good_decode(b) for b in r["branches"])
        first = min((b["times"][0] for b in r["branches"] if b["times"]), default=None)
        records.append(dict(
            id=r["id"], problem_sha256=r["prompt_sha256"], scheduled_s=r["scheduled"]-zero,
            done_s=r["done"]-zero, final_ms=r.get("final_ms"), status=r["status"],
            scored_answer=r["id"] in checked, verified_or_cot=done,
            correct=ok and bool(r.get("correct")), decode_pass=decode,
            first_branch_token_ms=first,
        ))
    count = (len(records),len(valid),len(verified),sum(r["correct"] for r in records),
             sum(r["decode_pass"] for r in records))
    required = (index["count"],index["complete"],index["verified"],index["correct"],
                index["interactive"]["decode_pass"])
    if count != required:
        raise ValueError(f"Request facts do not reproduce indexed counts: {index['path']}.")
    if stats([r["final_ms"] for r in records if r["status"]=="OK"]) != index["final_ms"]:
        raise ValueError(f"Request facts do not reproduce indexed Final Time: {index['path']}.")
    joint = sum(r["verified_or_cot"] and r["decode_pass"] and r["final_ms"]<=60000 and
                r["first_branch_token_ms"] is not None and r["first_branch_token_ms"]<=5000
                for r in records)
    if joint != index["interactive"]["verified_joint"]:
        raise ValueError(f"Request facts do not reproduce indexed Interactive coverage: {index['path']}.")
    duration = max(r["done_s"] for r in records)
    if not isclose(duration,index["duration_s"]):
        raise ValueError(f"Request facts do not reproduce indexed duration: {index['path']}.")
    for d in index["service_deadlines"]:
        on_time = [r for r in records if r["verified_or_cot"] and r["final_ms"]<=1000*d["deadline_s"]]
        if len(on_time) != d["verified_or_cot_complete"] or not isclose(
                sum(r["correct"] for r in on_time)/duration,d["correct_goodput"]):
            raise ValueError(f"Request facts do not reproduce indexed Deadline facts: {index['path']}.")
    return records


def receipt(root, index):
    path = (root/index["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or sha(path)!=index["sha256"]:
        raise ValueError(f"The exact indexed Native source is required: {path}.")
    with gzip.open(path,"rt") as stream:
        raw = json.load(stream)
    keys = ("path","sha256","experiment","case","arm","scope","pair","trace_key","arrival_input_key",
            "dataset","seed","gpus","generator_rev","verifier_rev","manifest_sha256","expect_v",
            "startup_epoch","measurement_epoch","count","duration_s","qps","realized_qps")
    return dict({k:index[k] for k in keys}, qualified=qualified(index),
                measurement_jit_events=len(index["warm"]["jit_in_measurement"]),
                requests=project(raw,index))


def run_one(spec):
    return receipt(*spec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path, action="append", required=True)
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    inputs = {}
    for f in a.runs:
        for run in json.loads(f.read_text())["runs"]:
            if a.only and run["experiment"] not in a.only:
                continue
            key = run["path"]
            if key in inputs and inputs[key]["sha256"] != run["sha256"]:
                raise ValueError("An indexed trace changed between inputs.")
            inputs[key] = run
    if not inputs:
        p.error("No matching indexed evidence.")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        cases = list(pool.map(run_one, ((root, row) for _,row in sorted(inputs.items()))))
    data = dict(scope="MEASURED_ONLINE / COMPACT_DERIVED_REQUEST_FACTS",
                boundary="Not the full Search DAG or sampler event log. Every arm points to the exact "
                         "original raw SHA-256. Does not preserve prompt text, generated text, or token IDs.",
                sources={str(f):sha(f) for f in a.runs}, arms=cases)
    with a.out.open("xb") as raw, gzip.GzipFile(fileobj=raw, filename="",mode="wb",mtime=0) as stream:
        stream.write(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode())
    print(f"{len(cases)} measured arms, {sum(len(c['requests']) for c in cases)} request facts.")


if __name__ == "__main__":
    main()
