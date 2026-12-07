"""Separate out-of-fold risk prediction from its ability to change a stop decision."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..joint import read
from ..prefix_client import stop_rule
from .hidden_demand import CUTS


GENERIC = ("generic", "queue", "verifier")
ADDED = ("user_dv_ready", "user_dv_cadence", "user_dv_search")


def audit(features, ablation, plan):
    scope = {}
    for n in CUTS:
        panel = ablation["results"][f"{n}_deadline"]["preds"]
        scope[n] = {k: {x["path"]: x for x in panel[k]} for k in ADDED}
    rows = []
    for arm in features:
        if arm["diagnostic"] or not all(arm["path"] in xs
                                         for models in scope.values() for xs in models.values()):
            continue
        snapshots = [x["snapshot"] for x in arm["prefixes"]]
        if tuple(s["rung"] for s in snapshots) != CUTS:
            raise ValueError("Compare the same as-of cutoffs for each policy.")
        truth = arm["label_deadline"]
        actions = {}
        for mode in (*GENERIC,*ADDED):
            config = dict(mode=mode if mode in GENERIC else "queue",
                         deadline_s=arm["deadline"],min_rung=plan["min_rung"],max_rung=plan["max_rung"])
            delayed = []
            result = dict(reason="CONTINUE_PAST_OBSERVED_CUTS",rung=None,extensions=delayed)
            for j, x in enumerate(snapshots):
                n = x["rung"]
                measured = stop_rule(config,snapshots[:j+1])
                if not measured["stop"]:
                    continue
                if mode in ADDED and measured["reason"]=="MATURED_DEADLINE_SUCCESS":
                    prediction = scope[n][mode][arm["path"]]
                    if prediction["label"]!=truth or prediction["group"]!=arm["group"]:
                        raise ValueError("Historical outcome or calibration fold changed.")
                    if prediction["p"]>=.5:
                        delayed.append(dict(rung=n,probability=prediction["p"]))
                        continue
                result.update(reason=measured["reason"],rung=n)
                break
            actions[mode] = result
        rows.append(dict(path=arm["path"],group=arm["group"],later_deadline_failure=truth,
                         raw_sha256=arm["raw_sha256"],actions=actions))
    def summary(mode):
        counts = Counter()
        for row in rows:
            a = row["actions"][mode]
            known_failure = row["later_deadline_failure"]
            sign = "long_fails" if known_failure else "long_passes"
            counts[f'{a["reason"]}:{sign}'] += 1
            if a["extensions"]:
                counts[f"EXTENDED:{sign}"] += 1
        return counts
    return dict(scope="OUT_OF_FOLD_AS_OF_STOPPING_DIAGNOSTIC",arms=len(rows),
                actual_deadline_failures=sum(r["later_deadline_failure"] for r in rows),
                n32_n64_n128=tuple(CUTS),cost_inferred=False,
                stop_summaries={k:summary(k) for k in (*GENERIC,*ADDED)},rows=rows,
                boundary="No cancelled arm was rerun. Continue past the sampled cuts is not "
                         "either success or failure. No extra profile cost, queue or ranking is inferred.")


def early_ranking(ablation, facts, root):
    """Rank already-observed equal prefixes without proclaiming early eligibility."""
    meta = {str(root/r["meta"]["path"]): r["meta"] for r in read(facts)}
    output = {}
    for n in CUTS:
        panel = ablation["results"][f"{n}_deadline"]["preds"]
        preds = {k:{x["path"]:x for x in rs} for k,rs in panel.items()}
        cohorts = defaultdict(list)
        for path,row in preds["user"].items():
            m=meta[path]
            k=(m["experiment"],m["trace_key"],tuple(m["gpus"]),m["count"],m["qps"])
            cohorts[k].append(dict(path=path,layout=m["layout"],long_passes=not row["label"]))
        samples=[]
        for k,options in cohorts.items():
            labels=[a["long_passes"] for a in options]
            layouts={tuple(a["layout"]) for a in options}
            if len(layouts)!=len(options) or not any(labels) or all(labels):
                continue
            rankings={mode:sorted(options,key=lambda row:(r[row["path"]]["p"],row["path"]))
                      for mode,r in preds.items()}
            samples.append(dict(cohort=k,options=options,rankings={k:[a["path"] for a in rs]
                           for k,rs in rankings.items()},hit={k:[any(a["long_passes"] for a in rs[:j])
                           for j in (1,2)] for k,rs in rankings.items()}))
        output[str(n)]=dict(total_cohorts=len(cohorts),mixed_pass_fail_cohorts=len(samples),
              arms=sum(len(r["options"]) for r in samples),
              hit={m:[sum(r["hit"][m][i] for r in samples) for i in (0,1)] for m in preds},
              cohorts=samples)
    return dict(scope="RETROSPECTIVE_CONTINUATION_PRIORITY_ONLY",cutoffs=output,
                boundary="Requires the same already-observed prefix on every shown arm. "
                         "The labels are historical interior-deadline pass or failure. "
                         "This is not cost-matched serving, quality-qualified placement, or final regret.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features","ablation","plan","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--facts",type=Path)
    parser.add_argument("--history-root",type=Path)
    args=parser.parse_args()
    ablation=json.loads(args.ablation.read_text())
    if ablation["scope"]!="RETROSPECTIVE_PREFIX_ABLATION" or sha(args.features)!=ablation["features_sha256"]:
        raise ValueError("The as-of features and out-of-fold probabilities do not match.")
    with gzip.open(args.features,"rt") as fp:
        features=json.load(fp)
    result=audit(features,ablation,json.loads(args.plan.read_text()))
    result["source_sha256"]={str(p):sha(p) for p in (args.features,args.ablation,args.plan)}
    if args.facts:
        if not args.history_root or sha(args.facts)!=ablation["historical_facts_sha256"]:
            raise ValueError("Use the matching archive facts and root to pair continuations.")
        result["continuation_priority"]=early_ranking(ablation,args.facts,args.history_root)
        result["source_sha256"][str(args.facts)]=sha(args.facts)
    save(args.out,result)


if __name__=="__main__":
    main()
