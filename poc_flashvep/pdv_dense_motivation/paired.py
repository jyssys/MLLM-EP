"""Pair native replays and independent live server starts without pooling their CIs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import re
from statistics import median, mean


LAYOUT = lambda row: "/".join(row["layout"])
EXPECTED_LAYOUTS = {
    2: {"pdv/pdv","pd/v","p/dv","pv/d"},
    3: {"pdv/pdv/pdv","pd/pd/v","p/d/v"},
}


def boot(values, statistic=mean, *, seed=906345, draws=4000):
    if not values:
        return {"estimate": None, "ci95": None, "n": 0}
    rng = Random(seed)
    dist = sorted(statistic(rng.choices(values, k=len(values))) for _ in range(draws)) if len(values) >= 3 else []
    return dict(estimate=statistic(values), n=len(values),
                ci95=[dist[round((draws-1)*p)] for p in (.025, .975)] if dist else None)


def metrics_by_deadline(row, ceiling):
    return next(d for d in row["deadlines"] if d["deadline_s"] == ceiling)


def policy_key(row):
    return (row["generator_rev"], row["verifier_rev"], row["algorithm"], row["width"],
            row["verify_every"], row["fanout"], row["rounds"])


def calibration(rows, experiment_ids):
    choices = {}
    for r in rows:
        if (r["experiment"] not in experiment_ids or LAYOUT(r) != "pd/v"
                or not r["arm"].endswith("_low") or r["algorithm"] == "cot"):
            continue
        key = policy_key(r)
        if key in choices and choices[key]["qps"] <= r["qps"]:
            continue
        p95 = r["final_ms"]["p95"]
        count = r["verified"]
        ok = [d for d in (30, 60, 120) if p95 is not None and count/r["count"] >= .9 and p95 <= d*800]
        choices[key] = dict(deadline=ok[0] if ok else 120, calibrated=bool(ok), path=r["path"],
                            p95_ms=p95, offered=r["count"], verified=count, qps=r["qps"])
    return choices


def within(r, deadline):
    m = metrics_by_deadline(r, deadline)
    return m["valid_verified"]/r["count"] >= .9 and complete_warm(r)


def complete_warm(r):
    return r["warm"]["qualified"] and r["warm"].get("shape_jit_qualified",True)


def paired_mode(row, mode):
    warm=row["warm"]
    return mode+"_saturation" if warm.get("planned",0)>=32 and (warm.get("wave") or 0)>=32 else mode


def paired_results(rows, known):
    matrix = defaultdict(dict)
    for r in rows:
        match = re.match(r"verify_(m[1-5])_r(\d+)_(ref|tuned)_", r["experiment"])
        if not match or r["scope"] != "LIVE_DENSE_POLICY" or r["count"] < 128:
            continue
        pair,repeat,mode=match.groups()
        key = (pair,repeat,paired_mode(r,mode),r["budget"],r["trace_key"])
        layout = LAYOUT(r)
        if layout in matrix[key]:
            raise ValueError(f"Repeated layout in a single paired cell: {key}, {layout}")
        matrix[key][layout] = r
    gathered = defaultdict(list)
    cross = []
    for key, arms in matrix.items():
        model_pair, repeat, mode, budget, _ = key
        base_name = "/".join(["pdv"]*budget)
        if base_name not in arms:
            continue
        base = arms[base_name]
        policy = policy_key(base)
        calibration_receipt = known.get(policy)
        deadline = calibration_receipt["deadline"] if calibration_receipt else 60
        cells = [r for r in arms.values() if within(r, deadline) and r["accuracy"] >= base["accuracy"]-.05-1e-9]
        rank = sorted(cells, key=lambda r: (-metrics_by_deadline(r, deadline)["verified_completion_goodput"],
                                            r["final_ms"]["p95"], LAYOUT(r)))
        completed = [r for r in arms.values() if r["final_ms"]["p95"] is not None]
        latency = min(completed, key=lambda r: (r["final_ms"]["p95"], LAYOUT(r))) if completed else None
        correct = max(cells, key=lambda r: (metrics_by_deadline(r,deadline)["correct_verified_goodput"],
                                            -r["final_ms"]["p95"])) if cells else None
        full_matrix=EXPECTED_LAYOUTS.get(budget,{base_name})<=arms.keys()
        cross.append(dict(pair=model_pair, repeat=int(repeat), mode=mode, gpu_budget=budget, width=base["width"],
                          interval=base["verify_every"], algorithm=base["algorithm"], qps=base["qps"],
                          deadline_s=deadline, deadline_from_calibration=calibration_receipt is not None,
                          calibration_passed=(calibration_receipt["calibrated"] if calibration_receipt else None),
                          tested=sorted(arms), qualified=[LAYOUT(r) for r in rank],
                          complete_matrix=full_matrix,
                          winner=(LAYOUT(rank[0]) if rank else "NO_FEASIBLE_PLACEMENT") if full_matrix else "NOT_MEASURED",
                          latency_only_winner=(LAYOUT(latency) if latency else None) if full_matrix else "NOT_MEASURED",
                          correct_verified_winner=(LAYOUT(correct) if correct else None) if full_matrix else "NOT_MEASURED",
                          restricted_to_measured_set=True, trace_key=base["trace_key"]))
        baselines = [base_name]
        if budget == 3 and "pd/pd/v" in arms:
            baselines.append("pd/pd/v")
        for reference in baselines:
            for name, r in arms.items():
                if name == reference or (reference != base_name and name != "p/d/v"):
                    continue
                group = (model_pair, mode, budget, base["algorithm"], base["width"], base["verify_every"],
                         base["qps"], base["dataset"], reference, name)
                gathered[group].append((int(repeat), deadline, calibration_receipt is not None, arms[reference], r))
    result = []
    direct = []
    for group, pairs in gathered.items():
        model_pair, mode, budget, algo, width, interval, qps, dataset, reference, layout = group
        pairs.sort()
        base_starts = {b["startup_epoch"] for _, _, _, b, _ in pairs}
        candidate_starts = {r["startup_epoch"] for _, _, _, _, r in pairs}
        if len(base_starts) != len(pairs) or len(candidate_starts) != len(pairs):
            raise ValueError("Independent performance pairs must use distinct server starts.")
        effects = []
        for repeat, deadline, calibrated, b, r in pairs:
            bm, rm = (metrics_by_deadline(x, deadline) for x in [b,r])
            ratios = {}
            for key, numerator, denominator in [
                ("final_p95", r["final_ms"]["p95"], b["final_ms"]["p95"]),
                ("completion_goodput", rm["verified_completion_goodput"], bm["verified_completion_goodput"]),
                ("correct_verified_goodput", rm["correct_verified_goodput"], bm["correct_verified_goodput"]),
                ("tbt_p99", r["tbt_ms"]["p99"], b["tbt_ms"]["p99"]),
            ]:
                ratios[key] = numerator/denominator if numerator is not None and denominator else None
            effects.append(dict(repeat=repeat, deadline_s=deadline, base=b["path"], candidate=r["path"],
                                ratios=ratios, deadline_from_calibration=calibrated,
                                qualification=within(r,deadline) and complete_warm(b),
                                reference_qualification=within(b,deadline),
                                reference_jit_in_measurement=len(b["warm"].get("jit_in_measurement",[])),
                                candidate_jit_in_measurement=len(r["warm"].get("jit_in_measurement",[])),
                                reference_decode_pass=b["interactive"]["decode_pass"],
                                candidate_decode_pass=r["interactive"]["decode_pass"],
                                offered=r["count"],
                                absolute_accuracy_change=r["accuracy"]-b["accuracy"]))
        distributions = {k: boot([r["ratios"][k] for r in effects if r["ratios"][k] is not None], median)
                         for k in effects[0]["ratios"]}
        delta = defaultdict(list)
        for _, _, _, b, r in pairs:
            a, c = (set(x["outcomes"]["correct_ids"]) for x in (b, r))
            # Zero differences contribute too. Include every measured ID.
            for problem in b["outcomes"]["offered_ids"]:
                delta[problem].append((problem in c)-(problem in a))
        accuracy = boot([mean(x) for x in delta.values()])
        mature = (len(pairs) >= 3 and all(e["deadline_from_calibration"] and e["qualification"]
                                          and e["absolute_accuracy_change"] >= -.05-1e-9
                                          for e in effects)
                  and accuracy["estimate"] >= -.05)
        latency = all(e["ratios"]["final_p95"] is not None and e["ratios"]["final_p95"] < 1 for e in effects)
        gp = all(e["ratios"]["completion_goodput"] is not None and e["ratios"]["completion_goodput"] > 1
                 for e in effects)
        favorable = mature and ((latency and distributions["final_p95"]["estimate"] <= .85) or
                                (gp and distributions["completion_goodput"]["estimate"] >= 1.15))
        output = dict(pair=model_pair, mode=mode, budget=budget, algorithm=algo, width=width, interval=interval,
                      qps=qps, dataset=dataset, reference=reference, layout=layout, pairs=effects,
                      ratios=distributions, quality_paired=accuracy, repeat_qualified=mature)
        if reference == "/".join(["pdv"]*budget):
            result.append(dict(output, favorable_to_agg=favorable))
        else:
            direct.append(dict(output, favorable_to_hybrid=favorable))
    return dict(bootstrap_independent_unit="distinct paired server starts for performance; unique problem for quality",
                calibrations=list(known.values()), comparisons=result, hybrid_comparisons=direct, crossovers=cross)


def long_load_repeats(rows):
    """Treat repeated prompts as load only, and pair performance at server-start scope."""
    groups=defaultdict(dict)
    names={"m1_load512_3g","m1_load512_q4_r2","m1_load512_q4_r3"}
    two=("pdv/pdv/pdv","pd/pd/v")
    for row in rows:
        if row["experiment"] in names and row["count"]==512 and row["qps"]==4:
            groups[row["experiment"],row["trace_key"]][LAYOUT(row)]=row
    evidence=[]
    for (name,key),arms in sorted(groups.items()):
        if not all(k in arms for k in two):
            continue
        cells={}
        for k in two:
            r=arms[k]
            d=metrics_by_deadline(r,30)
            cells[k]=dict(path=r["path"],sha256=r["sha256"],gpus=r["gpus"],startup_epoch=r["startup_epoch"],
                          final_p95_ms=r["final_ms"]["p95"],complete=r["complete"],offered=r["count"],
                          verified_by_30=d["valid_verified"],correct_goodput_30=d["correct_verified_goodput"],
                          verified_goodput_30=d["verified_completion_goodput"],
                          legacy_decode_pass=r["interactive"]["decode_pass"],
                          v_queue_mean_ms=r["native"].get("v",{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms"),
                          arrival_blocks=[x["final_ms"]["p95"] for x in r["backlog"]["arrival_order_quartiles"]],
                          warm=complete_warm(r))
        a,b=(cells[k] for k in two)
        ratios={k:b[k]/a[k] if a[k] and b[k] is not None else None
                for k in ("final_p95_ms","correct_goodput_30","verified_goodput_30")}
        evidence.append(dict(experiment=name,trace_key=key,paired_key=two,cells=cells,
                             qualified_warm=a["warm"] and b["warm"],hybrid_over_agg=ratios))
    qualified=[r for r in evidence if r["qualified_warm"]]
    for k in two:
        if len({r["cells"][k]["startup_epoch"] for r in qualified})!=len(qualified):
            raise ValueError("Long-cohort effects require independent native server starts for each layout.")
    summary={k:boot([v for r in qualified if (v:=r["hybrid_over_agg"][k]) is not None],median)
             for k in ("final_p95_ms","correct_goodput_30","verified_goodput_30")}
    return dict(evidence=evidence,summary=summary,known_unique_problems_per_start=128,
                scope="Matched online load check. Each start repeats the same 128 problems four times. "
                      "Group p95 and goodput do not establish sustainable capacity or quality non-inferiority.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--calibration", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = json.loads(a.runs.read_text())["runs"]
    choices = calibration(rows, set(a.calibration))
    data=paired_results(rows, choices)
    data["long_load_repeats"]=long_load_repeats(rows)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
