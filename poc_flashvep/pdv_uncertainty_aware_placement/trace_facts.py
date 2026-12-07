"""Join measured run receipts to compact Search work and event facts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.measure import clean_verified, work
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .signals import offline_prefixes


DEADLINES = {"m1": 30, "m2": 180, "m3": 60, "m4": 180, "m5": 60}
COUNTS = ("d_tokens","v_candidates","v_input","v_critique","v_verdict_input")
KEEP = ("experiment","case","arm","scope","run_purpose","dataset","pair","algorithm",
        "width","verify_every","fanout","rounds","trace_key","arrival_input_key","arrival_kind",
        "qps","realized_qps","count","unique_problems","budget","gpus","layout","settings",
        "seed","warm","sustained","failed","verified","correct","duration_s","startup_epoch",
        "path","sha256","manifest_sha256","generator_rev","verifier_rev")


def round_facts(row):
    by = defaultdict(Counter)
    cumulative = {"root": 0}
    for gen in row["generations"]:
        bucket = by[gen["round"]]
        bucket["p_tokens"] += gen["input_tokens"]
        bucket["g_groups"] += 1
    for br in row["branches"]:
        d = len(br["token_ids"])
        parent = cumulative.get(br["parent_id"])
        if parent is not None:
            cumulative[br["id"]] = parent+d
        b = by[br["round"]]
        b["d_tokens"] += d
        b["branches"] += 1
        b["length_caps"] += br.get("finish_reason") == "length"
    for ve in row["verifications"]:
        if "scores" not in ve or "v_ready" not in ve:
            continue
        b = by[ve["round"]]
        b["v_groups"] += 1
        b["v_candidates"] += len(ve["scores"])
        b["v_input"] += sum(ve.get("input_tokens", []))
        b["v_critique"] += sum(ve.get("v_critique_output_lengths", []))
        b["v_verdict_input"] += sum(ve.get("v_verdict_input_tokens", []))
        for branch in ve["branches"]:
            if branch in cumulative:
                b["v_generator_lineage"] += cumulative[branch]
                b["v_lineage_candidates"] += 1
    return [dict(round=r, **b) for r, b in sorted(by.items())]


def request(row, trace_zero, *, expect_v):
    book = work(row)
    rounds = round_facts(row)
    if any(sum(g.get(k,0) for g in rounds) != book[k] for k in COUNTS):
        raise ValueError(f"Round and request work disagree: {row['id']}.")
    return dict(problem=row["id"].split("@load",1)[0], prompt_hash=row["prompt_sha256"],
                initial_tokens=row["input_tokens"], valid=clean_verified(row,expect_v),
                policy=row.get("search_algorithm"), round_cap=bool(row.get("selected_hit_round_or_boundary_cap")),
                work=book, rounds=rounds,
                scheduled_s=row["scheduled"]-trace_zero,
                observed_done_s=row["done"]-trace_zero)


def burst_views(raw):
    zero = raw["zero"]
    span = raw["rows"][-1]["scheduled"]-zero
    if span < 5:
        return {}
    left,right = .2*span,.9*span
    events=[]
    for row in raw["rows"]:
        for v in row["verifications"]:
            s = v.get("v_submit",0)-zero
            if left <= s < right:
                # Include failed or unfinished submissions when branch IDs
                # exist. An unavailable payload is distinct from zero tokens.
                lengths = v.get("input_tokens")
                events.append((s,len(v.get("branches",())),sum(lengths) if lengths else None))
    result={}
    for width in (.05,.1,.5,1.):
        n = int((right-left)/width)
        if not n:
            continue
        bins = [0]*n
        tokens=[0]*n
        count=0
        incomplete=0
        for s, v, length in events:
            i=int((s-left)/width)
            if i<n:
                bins[i]+=v
                tokens[i]+=length or 0
                count+=1
                incomplete+=length is None
        def report(xs):
            ordered=sorted(xs)
            return dict(mean=mean(xs),p95=ordered[min(len(ordered)-1,int(.95*len(ordered)))],
                        max=max(xs),peak_to_mean=max(xs)/mean(xs) if sum(xs) else None)
        result[str(width)]=dict(window_s=width,bins=n,group_events=count,
                                candidates=report(bins),
                                input_tokens=None if incomplete else report(tokens),
                                missing_input_events=incomplete)
    return result


def project(spec):
    root,r,include_problem_facts = spec
    raw_path = root/r["path"]
    if not raw_path.resolve().is_relative_to(root.resolve()) or sha(raw_path) != r["sha256"]:
        raise ValueError(f"Trace identity changed: {raw_path}.")
    with gzip.open(raw_path, "rt") as f:
        raw = json.load(f)
    if raw["manifest_sha256"] != r["manifest_sha256"] or len(raw["rows"]) != r["count"]:
        raise ValueError(f"Trace and index disagree: {raw_path}.")
    expect_v = r["expect_v"]
    requests = []
    needed = [x for x in raw["rows"] if clean_verified(x, expect_v)]
    joined = dict(measured_valid=len(needed), recomputed={})
    if needed:
        amounts=[work(x) for x in needed]
        for k, x in amounts[0].items():
            value=mean(d[k] for d in amounts)
            prior=r["per_verified_work"][k]["mean"]
            if not isclose(value, prior, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Demand index differs for {raw_path}: {k}.")
            joined["recomputed"][k]=value
    if include_problem_facts:
        requests=[request(x,raw["zero"],expect_v=expect_v) for x in raw["rows"]]
    return dict(meta={k:r.get(k) for k in KEEP},
                join=joined,requests=requests, prefixes=offline_prefixes(raw,DEADLINES[r["pair"]]),
                burst=burst_views(raw))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--index",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    rows={}
    for path in a.index:
        for row in json.loads(path.read_text())["runs"]:
            if row["pair"] not in DEADLINES or row["scope"]=="FIXED_REPLAY":
                continue
            before=rows.setdefault(row["path"],row)
            if before["sha256"]!=row["sha256"]:
                raise ValueError("Two indices identify different bytes as one trace.")
    # Do not treat five copies of one request on five layouts as independent
    # examples for the demand model. Keep all arms for prefix adjudication.
    by=defaultdict(list)
    for r in rows.values():
        by[r["pair"],r["trace_key"],r["algorithm"]].append(r)
    picked={min(g,key=lambda r:(not (r["warm"]["qualified"] and r["warm"]["shape_jit_qualified"]),
                                r["failed"],r["duration_s"],r["path"]))["path"] for g in by.values()}
    a.out.mkdir(parents=True,exist_ok=False)
    tally=Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool, gzip.open(a.out/"facts.jsonl.gz","xt") as dest:
        for row in pool.map(project,[(a.root,r,k in picked) for k,r in sorted(rows.items())]):
            tally.update(arms=1,request_facts=len(row["requests"]),prefixes=len(row["prefixes"]))
            dest.write(json.dumps(row,separators=(",",":"))+"\n")
    save(a.out/"trace_join_receipt.json",dict(index_sha256={str(x):sha(x) for x in a.index},
         facts_sha256=sha(a.out/"facts.jsonl.gz"),counts=tally,
         limit="Historical timing cutoffs are offline prefix reconstructions. They are not actual policy stops. "
               "Detailed demand uses a representative measured arm per trace, never all replicated arms."))
    print(json.dumps(tally,sort_keys=True))


if __name__=="__main__":
    main()
