"""Audit real reserved profiling cost and pair outcomes from locked Native runs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.evaluate import interval, pct
from ..pdv_capacity_aware_placement.optimizer import save, sha


OBJECTIVE = "eligible_goodput"
BASELINES = ("profile_tri", "profile_emp", "profile_halving", "profile_generic",
             "profile_queue", "profile_long", "profile_incumbent_generic", "B1_FixedHybrid", "A0", "A1")
PROPOSED = ("pred_D4", "robust_D4", "profile_a1_phase", "profile_phase",
            "profile_burst", "profile_joint_scout", "profile_incumbent_generic", "profile_incumbent_phase")


def summarize(sequence):
    return dict(n=len(sequence), median=pct(sequence, .5), p90=pct(sequence, .90),
                p95=pct(sequence, .95), worst=max(sequence, default=None))


def cells_by_family(reports):
    seen = set()
    result = defaultdict(list)
    for path, report in reports:
        for c in report["cells"]:
            identity = (c["pair"], c["family"], c["experiment"])
            if identity in seen:
                raise ValueError(f"Repeated held-out server start in {path}: {identity}.")
            seen.add(identity)
            result[identity[:2]].append(c)
    return result


def cost_of(cell, method):
    if not method.startswith("profile_"):
        # Historical calibration is common, but not priced here.
        return dict(total_gpu_s=0., historic=True, budget_gpu_s=None, within_budget=None)
    return cell["profiling"].get(method.removeprefix("profile_"))


def paired_effect(rows, key):
    values=[r[key] for r in rows if r[key] is not None]
    return dict(starts=len(values),median=pct(values,.5),mean=sum(values)/len(values) if values else None,
                mean_ci95=interval(values) if len(values)>=2 else None)


def compare(cells, method, baseline, *, objective):
    pairs = []
    across = []
    for (model, family), starts in sorted(cells.items()):
        usable = [c for c in starts if {method, baseline} <= c["choices"].keys()]
        if not usable:
            continue
        candidate, incumbent = (cost_of(usable[0], m) for m in (method, baseline))
        if candidate is None or incumbent is None:
            continue
        a_cost, b_cost = (v["total_gpu_s"] for v in (candidate, incumbent))
        for c in usable:
            if (cost_of(c, method), cost_of(c, baseline)) != (candidate, incumbent):
                raise ValueError(f"{family} changed its profiling charges across starts.")
        cap_matched = candidate["budget_gpu_s"] == incumbent["budget_gpu_s"] and bool(
            candidate["within_budget"] and incumbent["within_budget"])
        rows = []
        for c in usable:
            r = c["results"][objective]
            a, b = (r["methods"][m] for m in (method, baseline))
            if not a["observed"] or not b["observed"]:
                continue
            gain = a["goodput"]/b["goodput"]-1 if a["eligible"] and b["eligible"] and b["goodput"] else None
            latency_ratio = a["p95_ms"]/b["p95_ms"] if (
                a["eligible"] and b["eligible"] and a["p95_ms"] is not None and b["p95_ms"]) else None
            delta = a["regret"]-b["regret"] if a["regret"] is not None and b["regret"] is not None else None
            row = dict(experiment=c["experiment"], selection=[a["key"], b["key"]],
                       same_selection=a["key"] == b["key"], eligible=[a["eligible"], b["eligible"]],
                       missed=[a["missed"], b["missed"]], regret_delta=delta,
                       goodput_change_both_eligible=gain,
                       p95_ratio_both_eligible=latency_ratio)
            rows.append(row)
            pairs.append(row)
        if not rows:
            continue
        deltas = [x["regret_delta"] for x in rows if x["regret_delta"] is not None]
        savings = 1-a_cost/b_cost if b_cost > 0 else None
        across.append(dict(pair=model, family=family, observed_starts=len(rows),
            same_cap_and_both_within=cap_matched, charges_gpu_s=[a_cost, b_cost],
            cap_gpu_s=[candidate["budget_gpu_s"], incumbent["budget_gpu_s"]],
            cost_saved_fraction=savings, equal_selection=all(x["same_selection"] for x in rows),
            mean_regret_delta=sum(deltas)/len(deltas) if deltas else None,
            p95_ratio=paired_effect(rows,"p95_ratio_both_eligible"),
            goodput_change=paired_effect(rows,"goodput_change_both_eligible"),
            comparable_pareto_improvement=(cap_matched and a_cost <= b_cost and bool(deltas)
                and all(d <= 1e-12 for d in deltas) and
                (any(d < -1e-12 for d in deltas) or a_cost < b_cost)),
            selection_comparisons=rows))
    deltas = [r["regret_delta"] for r in pairs if r["regret_delta"] is not None]
    return dict(objective=objective, method=method, baseline=baseline,
                families=across, included_profiles=len(across), included_starts=len(pairs),
                same_selection=sum(r["same_selection"] for r in pairs),
                known_regret_starts=len(deltas), regret_improved=sum(x < -1e-12 for x in deltas),
                regret_worsened=sum(x > 1e-12 for x in deltas),
                regrets_equal=sum(abs(x) <= 1e-12 for x in deltas))


def judge(reports):
    by = cells_by_family(reports)
    objectives = (OBJECTIVE, "eligible_goodput_registered",
                  "sustained_eligible_goodput", "sustained_eligible_goodput_registered")
    aggregate = {}
    for objective in objectives:
        methods = defaultdict(list)
        counts = Counter()
        for c in (x for starts in by.values() for x in starts):
            # Do not classify an incomplete restricted candidate set as a
            # fully observed no-eligible-placement cell.
            if c["missing_layouts"]:
                counts["incomplete_candidate_set"] += 1
                continue
            for method, record in c["results"][objective]["methods"].items():
                methods[method].append(record)
            counts["complete_candidate_set"] += 1
            counts["cells_with_restricted_best"] += c["results"][objective]["restricted_best"] is not None
        summary = {}
        for method, records in methods.items():
            regret = [r["regret"] for r in records if r["regret"] is not None]
            ratios = [r["relative_p95_to_best"] for r in records if r["relative_p95_to_best"] is not None]
            summary[method] = dict(scope_starts=len(records), regret=summarize(regret),
                missed=sum(r["missed"] for r in records),
                false_feasible=sum(r["false_feasible"] for r in records),
                unmeasured_selection=sum(not r["observed"] for r in records),
                selected=sum(r["key"] is not None and r["observed"] for r in records),
                selected_eligible_p95_ratio=summarize(ratios))
        aggregate[objective] = dict(cells=counts, methods=summary)
    complete = {k: [c for c in starts if not c["missing_layouts"]] for k, starts in by.items()}
    comparisons = [compare(complete, a, b, objective=OBJECTIVE)
                   for a in PROPOSED for b in BASELINES if a!=b]
    return dict(scope="LOCKED_NATIVE_PAIRED_SELECTION_AND_RESERVATION_COST",
                objective=OBJECTIVE, aggregate=aggregate,
                paired_comparisons=[c for c in comparisons if c["included_profiles"]],
                shortlist_audit=shortlists(complete),
                caveat="A common ceiling is not equal spending. Compare actual reservation GPU-seconds. "
                "One cold profiling choice is reused across paired starts and charged once per family. "
                "Calibration-only baselines show zero incremental replay, not zero development cost. "
                "Near-ceiling p95 differences and correlated repeated starts do not prove tail reliability.")


def shortlists(families):
    results=defaultdict(list)
    for c in (r for starts in families.values() for r in starts):
        best=c["results"][OBJECTIVE]["restricted_best"]
        eligible={k for k,r in c["metrics"].items() if r["eligible"]}
        for mode,p in c["profiling"].items():
            ranking=p.get("ranked_candidates",[])
            if not ranking:
                continue
            profiled=set(p.get("profile_feasible_candidates",[]))
            tested=set(p.get("measured_candidates",[]))
            results[mode].append(dict(experiment=c["experiment"],best=best,n_eligible=len(eligible),
                top_1=best in ranking[:1] if best else None,
                top_3=best in ranking[:3] if best else None,
                top_5=best in ranking[:5] if best else None,
                best_tested=best in tested if best else None,
                eligible_not_tested=sorted(eligible-tested),
                eligible_outside_shortlist=sorted(eligible-set(p["shortlist"])),
                early_feasible_but_final_fails=sorted(profiled-eligible)))
    return dict(modes=results,limit="Omission from a shortlist or completed probes is not a structural memory prune. "
                "Feasibility and recall are restricted to fully measured, registered candidate sets.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heldout", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sources = [(q, json.loads(q.read_text())) for q in a.heldout]
    if any(data["scope"] != "MEASURED_NATIVE_HELD_OUT" for _, data in sources):
        p.error("Use only decisions and traces bound by the Native held-out evaluator.")
    result = judge(sources)
    result["source_sha256"] = {str(q): sha(q) for q, _ in sources}
    save(a.out, result)


if __name__ == "__main__":
    main()
