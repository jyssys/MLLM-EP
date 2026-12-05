"""Check whether a ProcessBench detection gap persists without a score threshold."""

import argparse
import gzip
import json
from pathlib import Path
from random import Random

from ..pd_tts_salience_workload_reduction.serve import sha


def auc(items):
    """Probability that a positive has a higher score, counting a tie as half."""
    by_score = {}
    for score,is_error in items:
        pair=by_score.setdefault(score,[0,0])
        pair[int(is_error)] += 1
    n_pos=sum(v[1] for v in by_score.values())
    n_neg=sum(v[0] for v in by_score.values())
    if not n_pos or not n_neg:
        return None
    lower=won=0
    for neg,pos in (by_score[k] for k in sorted(by_score)):
        won += pos*(2*lower+neg)
        lower += neg
    return won/(2*n_pos*n_neg)


def metrics(rows):
    req, steps = [], []
    exact_error=exact_clean=n_error=n_clean=0
    for row in rows:
        index=row["label"]
        p=row["probabilities"]
        if not p or not -1 <= index < len(p):
            raise ValueError(f"Invalid first-error index for {row['id']}.")
        if index < 0:
            exact_clean+=row["pred"]==index
            n_clean+=1
            steps.extend((1-s,False) for s in p)
        else:
            exact_error+=row["pred"]==index
            n_error+=1
            steps.extend((1-s,False) for s in p[:index])
            steps.append((1-p[index],True))
        req.append((1-min(p),index>=0))
    a=exact_error/n_error if n_error else None
    b=exact_clean/n_clean if n_clean else None
    return dict(request_auc=auc(req),known_step_auc=auc(steps),
                known_prefix_correct_steps=len(steps)-n_error,
                exact_first_error=exact_error,error_processes=n_error,
                exact_clean_process=exact_clean,clean_processes=n_clean,
                first_error_exact_accuracy=a,clean_exact_accuracy=b,
                official_style_f1=2*a*b/(a+b) if a is not None and b is not None and a+b else None)


def audit(records, seed=907548, draws=4000):
    left,right=(r["rows"] for r in records)
    ids=lambda rows: [(r["id"],r["label"],len(r["probabilities"])) for r in rows]
    if (not left or ids(left)!=ids(right)
            or records[0]["manifest_sha256"]!=records[1]["manifest_sha256"]
            or len({r["id"] for r in left})!=len(left)):
        raise ValueError("Audit requires the same unique labeled processes and step counts.")
    base,candidate=metrics(left),metrics(right)
    compared=("request_auc","known_step_auc","official_style_f1")
    rng=Random(seed)
    dist={kind:[] for kind in compared}
    for _ in range(draws):
        choice=rng.choices(range(len(left)),k=len(left))
        a,b=(metrics([data[i] for i in choice]) for data in (left,right))
        for k in compared:
            if a[k] is not None and b[k] is not None:
                dist[k].append(b[k]-a[k])
    ci={}
    for k, values in dist.items():
        values.sort()
        ci[k]=dict(delta=candidate[k]-base[k] if candidate[k] is not None and base[k] is not None else None,
                   ci95=[values[round((len(values)-1)*p)] for p in (.025,.975)] if values else None,
                   valid_draws=len(values))
    return dict(evidence="CORRECTNESS_ONLY",models=[r["verifier_revision"] for r in records],
                manifest_sha256=records[0]["manifest_sha256"],n=len(left),thresholds=[r["score_threshold"] for r in records],
                baseline=base,candidate=candidate,paired_candidate_minus_baseline=ci,bootstrap_seed=seed,
                limitation="Sample of held-out labeled processes, not online Search quality. "
                "The response score uses max step risk. The known-step ROC excludes all steps after the first error. "
                "Bootstrap unit is the process, not the step. No new threshold or online policy is fitted.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","candidate","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    docs=[json.loads(gzip.decompress(q.read_bytes())) for q in (a.baseline,a.candidate)]
    result=audit(docs)
    result["sources"]=[dict(path=str(q),sha256=sha(q)) for q in (a.baseline,a.candidate)]
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
