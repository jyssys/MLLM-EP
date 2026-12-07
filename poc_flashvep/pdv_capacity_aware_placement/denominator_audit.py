"""Compare registered drain-inclusive Goodput with a fixed matched exposure."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path

from .optimizer import save


def audit(evaluation, runs):
    source = {(r["path"], r["sha256"]): r for r in runs}
    output = []
    for cell in evaluation["cells"]:
        if cell["slo"] != "reasoning":
            continue
        arrivals_s = []
        gpus = set()
        arms = {}
        for key, receipt in cell["arms"].items():
            r = source[receipt["path"], receipt["sha256"]]
            if (r["trace_key"], r["count"]) != (cell["trace_key"], cell["count"]):
                raise ValueError("An arm does not match its frozen arrival trace.")
            if receipt["startup_epoch"] != r["startup_epoch"]:
                raise ValueError("An arm does not match its indexed server start.")
            gpus.add(tuple(r["gpus"]))
            arrivals_s.append(r["sustained"]["observation_horizon_s"])
            d = next(x for x in r["service_deadlines"] if x["deadline_s"] == cell["deadline"])
            a = cell["layout_truth"][key]
            n = d["verified_or_cot_complete"]
            if not isclose(d["completion_goodput"], a["goodput"]) or not isclose(
                    n / r["duration_s"], a["goodput"]):
                raise ValueError("Registered rate does not reproduce from the source.")
            arms[key] = dict(
                source=r["path"], raw_sha256=r["sha256"], arrived=r["count"],
                on_time=n, eligible=a["eligible"], stability=a["stability"],
                p95_ms=a["p95_ms"], measured_duration_s=r["duration_s"],
                original_goodput=a["goodput"], drain_s=r["sustained"]["drain_s"],
            )
        if not arms:
            continue
        observed_span = max(arrivals_s)
        if len(gpus) != 1 or not isclose(min(arrivals_s), observed_span, rel_tol=0., abs_tol=1e-4):
            raise ValueError("Compared arms have different GPUs or the scheduled horizon changed.")
        exposure = observed_span + cell["deadline"]
        eligible = [k for k, a in arms.items() if a["eligible"] and a["on_time"] > 0]
        for a in arms.values():
            a["common_exposure_goodput"] = a["on_time"] / exposure
        common_winner = min(eligible, key=lambda k: (-arms[k]["on_time"], arms[k]["p95_ms"], k),
                            default=None)
        original_winner = cell["oracle"]
        if (original_winner in eligible) != bool(common_winner):
            raise ValueError("Measured eligibility differed from the registered comparison.")
        count = arms[common_winner]["on_time"] if common_winner else None
        methods = {}
        for name, info in cell["methods"].items():
            key = info["choice"]
            r = arms.get(key)
            supported = info["structurally_supported"] and not info["unmeasured_choice"]
            got = r["on_time"] if r and key in eligible else 0
            methods[name] = dict(
                choice=key, eligible=bool(r and r["eligible"]),
                original_regret=info["regret"],
                common_exposure_regret=(count - got) / count if count and supported else None,
            )
        output.append(dict(
            cohort=cell["cohort"], experiment=cell["experiment"], pair=cell["pair"],
            budget=cell["budget"], qps=cell["qps"], deadline_s=cell["deadline"],
            offered=cell["count"], trace_key=cell["trace_key"], arrival_horizon_s=observed_span,
            common_followup_s=exposure, original_winner=original_winner,
            common_exposure_winner=common_winner, winner_changed=original_winner != common_winner,
            common_count_ties=[k for k in eligible if arms[k]["on_time"] == count],
            arms=arms, methods=methods,
        ))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "runs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    cells = audit(json.loads(a.evaluation.read_text()), json.loads(a.runs.read_text())["runs"])
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "common_exposure.json", dict(
        scope="DIAGNOSTIC_COMMON_EXPOSURE_SENSITIVITY",
        limit="Counts and original eligibility are unchanged. The common denominator is the last "
              "scheduled arrival offset plus the per-request deadline. It is not a steady-state "
              "capacity estimate. Equal counts share zero rate regret; p95 only gives a tie order. "
              "The primary drain-inclusive result and frozen choices are not replaced.",
        cells=cells,
    ))
    rows = [dict(experiment=c["experiment"], pair=c["pair"], budget=c["budget"],
                 offered=c["offered"], deadline_s=c["deadline_s"], scope="DIAGNOSTIC",
                 trace=c["trace_key"], key=k, **x, common_followup_s=c["common_followup_s"],
                 original_winner=k == c["original_winner"],
                 common_exposure_winner=k == c["common_exposure_winner"])
            for c in cells for k, x in c["arms"].items()]
    if rows:
        with (a.out / "common_exposure.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
