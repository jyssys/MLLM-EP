"""Read matched online cohorts and maintain separate historical evidence."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..sd_pdv_phase7.candidate_registry import native_layout, physical_plan
from ..sd_pdv_phase7.common import digest, origin, read, write
from ..sd_pdv_phase7.history_dataset import observation, validate_profile
from ..sd_pdv_phase7.latency_predictor import SLO, measured
from ..sd_pdv_phase8.serving import summarize as serving_metrics


KS = {"dflash": (7, 15), "eagle3": (3, 5, 7)}
FIXED_K = {"dflash": 15, "eagle3": 5}
PRIMARY = SLO(ttft_ms=2000, tpot_ms=10, burst_ms=100)
ALTERNATE = SLO(ttft_ms=2000, tpot_ms=20, burst_ms=100)


@lru_cache(maxsize=1024)
def plan(file):
    budget, p = physical_plan(file.parent/"plan.json")
    validate_profile(p)
    for child in p["servers"]:
        cmd = child["cmd"]
        if ("--max-num-batched-tokens" not in cmd or
                cmd[cmd.index("--max-num-batched-tokens")+1] != "8192"):
            raise ValueError("Worker-level token budget differs.")
        if child.get("phase9_scheduler"):
            c = child["phase9_scheduler"]
            if c["config"]["mode"] != "native" or c["sample"] or c["verify_cap"]:
                raise ValueError("Phase IX adaptive or instrumented scheduler.")
    return p, native_layout(p["layout"], budget)


def cohort(file, *, split="fit"):
    p, layout = plan(file)
    data = read(file)
    row = observation(data, p, layout, file, evaluation=split=="test")
    gpu_set = sorted({int(g) for w in p["servers"]
                      for g in w.get("target_physical_gpus", [w["gpu"]])})
    src = sorted({origin(r) for r in data["rows"]})
    row.update(origin_ids=src, same_gpu_set=gpu_set, split=split,
               elapsed_queue=serving_metrics(file, file.parents[3]),
               profile_name="Native uninstrumented, CUDA Graph, 8192")
    return row


def iter_current(raw, prefix, rejects=None, *, test=False):
    for file in sorted((raw/"runs").glob("*/*/[0-9][0-9]_*_0.json")):
        name = file.parents[1].name
        if not name.startswith(prefix):
            continue
        try:
            r = cohort(file, split="test" if test else "fit")
        except (ValueError, FileNotFoundError, KeyError, TypeError, AttributeError) as exc:
            if rejects is not None:
                rejects[str(file)] = str(exc)
            continue
        yield r


def historical(archive, raw, phase9=None):
    classes = {name: [] for name in "ABC"}
    origins = set()
    prompts = set()
    duplicates = set()
    omitted = Counter()
    unique = set()

    def add(label, r, source_ids):
        if r["path"] in unique:
            duplicates.add(r["path"])
            return
        l = native_layout(r["layout"], r["budget"])
        if max(l.target_tp, l.p_tp) != 1:
            omitted["Outside TP1 historical scope"] += 1
            return
        if r["method"] not in KS and r["method"] != "ar":
            omitted["Unregistered SD algorithm"] += 1
            return
        if not r["eligible_online"] or r.get("split") == "test":
            omitted["Outside fitting scope"] += 1
            return
        classes[label].append(r)
        unique.add(r["path"])
        origins.update(source_ids)
        prompts.update(x[9] for x in r["rows"])

    for label in "ABC":
        for record in read(archive/f"history_{label}.json"):
            src = Path(record["path"])
            try:
                _, layout = plan(src)
                if max(layout.target_tp, layout.p_tp) != 1:
                    omitted["Outside TP1 historical scope"] += 1
                    continue
                before = read(src)
                if before["manifest_sha256"] != record["manifest_sha256"]:
                    raise ValueError("Archived training bank differs from raw cohort.")
                raw_rows = before["rows"]
                if [r["prompt_sha256"] for r in raw_rows] != [r[9] for r in record["rows"]]:
                    raise ValueError("Archived historical tokens do not match the raw prompt hashes.")
                add(label, record, [origin(row) for row in raw_rows])
            except (ValueError, FileNotFoundError, KeyError) as exc:
                omitted[str(exc)] += 1
    rejected = {}
    if phase9:
        # Exclude the old sealed evaluation. Its bank was never part of the
        # Phase VII histories. Keep only Native development cohorts here.
        for record in iter_current(phase9, "dev_", rejected):
            add("B", record, record["origin_ids"])
    for record in iter_current(raw, "dev_", rejected):
        add("A", record, record["origin_ids"])
    return classes, dict(source_ids=sorted(origins), prompt_sha256=sorted(prompts),
                         omitted=dict(omitted), duplicate_paths=sorted(duplicates),
                         rejected_native_runs=rejected,
                         counts={s:len(v) for s,v in classes.items()},
                         offered={s:sum(len(r["rows"]) for r in v) for s,v in classes.items()})


def pair_key(r):
    return (r["scenario"], tuple(r["same_gpu_set"]))


def pass_label(a, b, tie=0.05):
    def sign(ratio):
        if abs(ratio - 1.) <= tie:
            return "tie"
        return "pd" if ratio < 1 else "agg"
    return f"{sign(a)}_ttft_{sign(b)}_tpot"


def aggregate_result(r, slo):
    y = measured(r, slo)
    q = r["summary"]
    values = [[float(v) for v in z[7]] for z in r["rows"]
              if z[6] and all(v is not None for v in z[7])]
    accepted = [a[8] for a in r["rows"] if a[8] is not None]
    spec = np.asarray([a[:3] for a in accepted]).sum(axis=0) if accepted else None
    tpot = q["tpot_ms"]["p95"]
    s = {"run":r["name"], "workload":r["workload"], "method":r["method"],"k":r["k"],
         "layout":r["layout"], "budget":r["budget"], "gpus":r["same_gpu_set"],
         "qps":r["features"]["qps"], "arrival":r["features"]["arrival"],
         "offered":y["offered"], "completed":q["completed"], "attaining":y["slo_count"],
         "attainment":y["attainment"],"goodput":y["goodput"],"tp95":tpot,
         "tok_s":q["output_tok_s"],"cohort":r["scenario"],"path":r["path"],
         "prompt_set_hash":r["prompt_set_hash"],"unique_documents":len(r.get("origin_ids", [])),
         "round_stat_coverage":len(accepted),"valid_joint_rows":len(values)}
    for stem in ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms"):
        s.update({f"{stem}_{k}":v for k,v in (q.get(stem) or {}).items()})
    if spec is not None:
        rounds, drafted, passed = map(int,spec)
        out = sum(a[5] for a in r["rows"] if a[8] is not None)
        after_first=sum(max(0,a[5]-1) for a in r["rows"] if a[8] is not None)
        prefix=[0]*max(len(a[3]) for a in accepted)
        for a in accepted:
            for i,n in enumerate(a[3]):
                prefix[i]+=int(n)
        s.update(rounds=rounds, drafted=drafted, accepted=passed, committed_with_rounds=out,
                 acceptance=passed/drafted if drafted else None,
                 committed_per_round=out/rounds if rounds else None,
                 rounds_per_output=rounds/out if out else None,
                 post_first_output_per_reported_round=after_first/rounds if rounds else None,
                 rounds_per_post_first_output=rounds/after_first if after_first else None,
                 accepted_prefix_histogram=prefix)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--phase9", type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    a.out.mkdir()
    history, receipt = historical(a.previous, a.raw, a.phase9)
    for source, rows in history.items():
        write(a.out/f"history_{source}.json", rows, compact=True)
    write(a.out/"history_receipt.json", receipt|{"previous_receipt_sha256":digest(a.previous/"history_receipt.json")})
    print("Eligible history:", receipt["counts"], "offered", receipt["offered"], flush=True)


if __name__ == "__main__":
    main()
