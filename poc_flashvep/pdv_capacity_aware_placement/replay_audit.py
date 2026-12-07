"""Join locked short trials to final outcomes without changing either decision."""

import argparse
import json
from pathlib import Path

from .budget import write_table
from .optimizer import save, sha


def short_rows(seal_path, receipt):
    wanted=receipt["replay"]["received"]
    if not wanted:
        return {}
    path=seal_path.parent/"short_measurements"/"runs.json"
    if sha(path)!=receipt["input_sha256"]["replay_metrics"]:
        raise ValueError(f"Short-trial source does not match the seal: {path}")
    source={r["path"]:r for r in json.loads(path.read_text())["runs"]}
    rows={}
    for key,identity in wanted.items():
        row=source[identity["path"]]
        if row["sha256"]!=identity["sha256"]:
            raise ValueError(f"Short-trial trace does not match the seal: {row['path']}")
        rows[key]=row,identity["qualified"]
    return rows


def request_metrics(row,deadline):
    if row is None:
        return {}
    r,qualified=row
    outcome=next(d for d in r["service_deadlines"] if d["deadline_s"]==deadline)
    return dict(source=r["path"],n=r["count"],realized_qps=r["realized_qps"],
                warm_qualified=qualified,goodput=outcome["completion_goodput"],
                by_deadline=outcome["verified_or_cot_complete"],p95_ms=r["final_ms"]["p95"])


def final_fields(cell,key):
    t=cell["layout_truth"].get(key,{})
    return dict(source=cell["arms"].get(key,{}).get("path"),warm_qualified=t.get("qualified_warm"),
                slo_ok=t.get("slo_ok"),quality_floor_ok=t.get("quality_floor_ok"),
                eligible=t.get("eligible"),stability=t.get("stability"),goodput=t.get("goodput"),
                p95_ms=t.get("p95_ms"))


def audit(cell,receipt,rows,top_k):
    decision=receipt["decisions"][str(top_k)]
    level=str(receipt["primary_level"])
    policies={"B6_TriInferStyle":decision["baselines"]["B6_TriInferStyle"]}
    if level in decision["replayed_methods"]:
        policies[f"A{level}_R{top_k}"]=decision["replayed_methods"][level]
    result=[]
    for method,policy in policies.items():
        chosen=policy["choice"]
        best=cell["oracle"]
        if chosen!=cell["methods"][method]["choice"]:
            raise ValueError(f"The final evaluation evaluated a different choice: {cell['experiment']}.")
        fc,fb=final_fields(cell,chosen),final_fields(cell,best)
        sc,sb=(request_metrics(rows.get(k),cell["deadline"]) for k in (chosen,best))
        shortlist=policy.get("shortlist",[])
        match=policy.get("replay_kind")=="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY"
        both=all(r.get("warm_qualified") for r in (sc,sb,fc,fb))
        # The observed signs are descriptive. Short and final cohorts may
        # have different seeds, realized load, or prompt distributions.
        reversal=(sc["goodput"]>sb["goodput"] and fc["goodput"]<fb["goodput"]
                  if match and both else None)
        result.append(dict(experiment=cell["experiment"],cohort=cell["cohort"],method=method,
            replay_budget=top_k,kind=policy.get("replay_kind"),offered_qps=cell["qps"],
            deadline_s=cell["deadline"],offered=cell["count"],choice=chosen,best=best,
            best_in_shortlist=best in shortlist if best and shortlist else None,
            measured_short_qualified=policy.get("replay_used",0),missing_final_arms=len(cell["missing_arms"]),
            short_goodput_rank_reversal=reversal,regret=cell["methods"][method]["regret"],
            **{f"{prefix}_{k}":d.get(k) for prefix,d in (("choice_short",sc),("best_short",sb)) for k in
               ("source","n","realized_qps","warm_qualified","goodput","by_deadline","p95_ms")},
            **{f"{prefix}_{k}":v for prefix,d in (("choice_final",fc),("best_final",fb)) for k,v in d.items()}))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,required=True)
    p.add_argument("--seal",type=Path,action="append",required=True)
    p.add_argument("--top-k",type=int,choices=(1,3,5),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    inputs={}
    for path in a.seal:
        r=json.loads(path.read_text())
        inputs[r["cell"]["name"]]=(r,short_rows(path,r))
    report=[]
    for cell in json.loads(a.evaluation.read_text())["cells"]:
        if cell["scope"]!="FINAL_HELD_OUT" or cell.get("slo")!="reasoning":
            raise ValueError("The audit requires a final Reasoning evaluation.")
        if cell["cohort"] not in inputs:
            raise ValueError(f"Missing decision receipt: {cell['cohort']}")
        seal,rows=inputs[cell["cohort"]]
        report.extend(audit(cell,seal,rows,a.top_k))
    a.out.mkdir(parents=True,exist_ok=False)
    write_table(a.out/"rank_reversal.csv",report)
    save(a.out/"audit.json",dict(scope="MEASURED_ONLINE / FIXED_SHORT_VS_FINAL",
        source_evaluation=str(a.evaluation),evaluation_sha256=sha(a.evaluation),
        limit="Rank reversals are descriptive. This is not a one-factor counterfactual or a fitted selection.",
        rows=report))


if __name__=="__main__":
    main()
