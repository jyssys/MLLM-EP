"""Join preselected configurations to the permitted online measurements."""

import argparse
from pathlib import Path
from statistics import mean, median

from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from .study_plan import canonical


def measured_group(candidates):
    if not candidates:
        return {}
    fields=("attainment","slo_goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95",
            "request_burst_p95_ms_p95","output_tok_s")
    selected = {k:median([r[k] for r in candidates if r.get(k) is not None])
                for k in fields if any(r.get(k) is not None for r in candidates)}
    selected["minimum_attainment"]=min(r["attainment"] for r in candidates)
    return selected | dict(starts=len(candidates), runs=[r["arm"] for r in candidates],
                           measured_feasible=selected["minimum_attainment"]>=.90)


def evaluate(lock, selection, mapping, results, old):
    exact = {r["arm"]:r for r in results if r["evidence"]=="LOCKED_HELDOUT_ONLINE"
             and r["scenario"]=="longbench_g3_q64"
             and set(map(int,r["same_gpu_set"]))=={0,1,2}}
    groups = {}
    for name,r in exact.items():
        arm=lock["arms"][name]
        key=fingerprint((arm["layouts"],arm["static_global"],arm["policy_config"]))
        groups.setdefault(key,[]).append(r)
    predictions = []
    for row in selection["rankings"]:
        expected=row["prediction"]
        candidates=groups.get(fingerprint(canonical(row)),[])
        summary=measured_group(candidates)
        predicted={f"predicted_{k}_p95":expected[k]["p95"] for k in
                   ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms") if k in expected}
        predictions.append(dict(layout=row["layout"],policy=row["policy"],tokens=row["batch_tokens"],
             prefill_cap=row["prefill_cap"],predicted_goodput=row["slo_goodput"],
             predicted_attainment=row["slo_attainment"],predicted_feasible=row["slo_attainment"]>=.90,
             **predicted,**summary,evidence="PREDICTED_BEFORE_LOCK"))
    finished=[r for r in predictions if r.get("starts")]
    eligible=[r for r in finished if r["predicted_feasible"]]
    oracle=max((r["slo_goodput"] for group in groups.values()
                if (r:=measured_group(group))["measured_feasible"]),default=None)
    rows=[]
    prior=next((r for r in old["predictions"]["ranking"] if r["layout"]==selection["fixed_m1"]["layout"]),None)
    for design in ("d4_m1","d3_worker","best_static","generic","generic_joint",
                   "joint","scheduler_only","sass_only"):
        picked=(selection.get(design) or {})
        rec=(picked.get("selected") or picked.get("best_effort") or picked)
        if design=="d4_m1":
            rec=prior or {}
        name=mapping.get(design)
        fact=exact.get(name)
        rows.append(dict(design=design,lock_arm=name,predicted_goodput=rec.get("slo_goodput"),
            predicted_attainment=rec.get("slo_attainment"),
            actual_layout=fact["layout"] if fact else None, actual_policy=fact["policy"] if fact else None,
            actual_attainment=fact["attainment"] if fact else None,
            actual_goodput=fact["slo_goodput"] if fact else None,
            measured_oracle_goodput=oracle,
            regret=(oracle-fact["slo_goodput"])/oracle if fact and oracle else None,
            evidence="LOCKED_HELDOUT_ONLINE" if fact else "UNMEASURED"))
    pred_count= len(finished)
    tp=sum(r["predicted_feasible"] and r["measured_feasible"] for r in finished)
    fp=sum(r["predicted_feasible"] and not r["measured_feasible"] for r in finished)
    fn=sum(not r["predicted_feasible"] and r["measured_feasible"] for r in finished)
    tn=pred_count-tp-fp-fn
    coverage=dict(predicted_rows=len(predictions), matched_predictions=pred_count,
           oracle_candidate_count=len(groups), oracle_goodput=oracle,
           predicted_feasible=len(eligible),
           feasibility_tp=tp,feasibility_fp=fp,feasibility_fn=fn,feasibility_tn=tn,
           false_feasible=fp, false_feasible_rate=fp/(tp+fp) if tp+fp else None,
           feasibility_precision=tp/(tp+fp) if tp+fp else None,
           feasibility_recall=tp/(tp+fn) if tp+fn else None,
           exact_arm_sharing={r["design"]:r["lock_arm"] for r in rows},
           supported_case="DFlash K15, LongBench, 6.4 req/s, 0/1/2")
    for pred,actual in (("predicted_attainment","attainment"),("predicted_goodput","slo_goodput"),
                         ("predicted_ttft_ms_p95","ttft_ms_p95"),("predicted_tpot_ms_p95","tpot_ms_p95"),
                         ("predicted_e2e_ms_p95","e2e_ms_p95")):
        errors=[abs(x[pred]-x[actual]) for x in finished if x.get(pred) is not None and x.get(actual) is not None]
        coverage[pred+"_mae"]=mean(errors) if errors else None
    return predictions, rows, coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("selection","lock","scopes","execution","prior","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    seal=read(a.lock)
    if seal["deployment_selection_sha256"]!=digest(a.selection):
        raise ValueError("The selection receipt does not match the sealed deployments.")
    predictions,rows,coverage=evaluate(seal,read(a.selection),
        read(a.scopes)["deployments"],read(a.execution),read(a.prior))
    a.out.mkdir(parents=True)
    csv_write(a.out/"deployment_candidate_predictions.csv",predictions)
    csv_write(a.out/"deployment_decisions_vs_actual.csv",rows)
    write(a.out/"deployment_prediction_accuracy.json",coverage)


if __name__=="__main__":
    main()
