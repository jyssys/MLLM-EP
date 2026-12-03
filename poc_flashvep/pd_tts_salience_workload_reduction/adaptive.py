"""Calibrate one label-free salience-mass rule before evaluating new documents."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .quality import load_gzip
from .salience import choose
from .serve import sha,write


RATIOS=(.3,.5,.7)
THRESHOLDS=(.5,.55,.60,.65,.70,.75,.8,.85,.9,.93,.95,.97,.99)


def choices(row,record):
    if row["prompt_sha256"]!=record["prompt_sha256"]:
        raise ValueError("Score and prompt token hashes differ.")
    scores=record["score"]
    lo,hi=row["context_span"]
    if any(x<0 for x in scores) or sum(scores[lo:hi])<=0:
        return [(1,1,choose(row,1,"span",scores))]
    denom=sum(scores[lo:hi])
    options=[]
    for rate in (*RATIOS,1):
        selected=choose(row,rate,"span",scores)
        captured=sum(scores[i] for i in selected["kept_original_positions"] if lo<=i<hi)/denom
        options.append((rate,captured,selected))
    return options


def select(options,threshold):
    return next((case for case in options if case[1]+1e-9>=threshold),options[-1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("calibrate","apply"))
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--full-quality",type=Path)
    p.add_argument("--span-quality",type=Path)
    p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    score_file=load_gzip(a.scores)
    if score_file["manifest_sha256"]!=sha(a.manifest):
        raise ValueError("Drafter scores were made for another manifest")
    lookup={r["id"]:r for r in score_file["rows"]}
    pool={r["id"]:choices(r,lookup[r["id"]]) for r in manifest["rows"]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.op=="calibrate":
        observed=json.loads(a.full_quality.read_text())+json.loads(a.span_quality.read_text())
        want={"quality_cal_full":1,"quality_cal_span30":.3,"quality_cal_span50":.5,"quality_cal_span70":.7}
        f1={want[arm["arm"]]:{r["id"]:r["f1"] for r in arm["details"]} for arm in observed if arm["arm"] in want}
        baseline=f1[1]
        sweep=[]
        for threshold in THRESHOLDS:
            token_count=0
            results=defaultdict(list)
            retained=[]
            for row in manifest["rows"]:
                rate,mass,prompt=select(pool[row["id"]],threshold)
                token_count+=len(prompt["prompt"])
                results[row["task"]].append(f1[rate][row["id"]]-baseline[row["id"]])
                retained.append(rate)
            saving=1-token_count/sum(len(r["prompt"]) for r in manifest["rows"])
            delta=mean(x for group in results.values() for x in group)
            per={task:mean(v) for task,v in results.items()}
            eligible=saving>=.30 and delta>=-.02 and min(per.values())>=-.05
            sweep.append(dict(threshold=threshold,token_reduction=saving,delta=delta,
                              task_delta=per,eligible=eligible,fallbacks=retained.count(1)))
        possible=[r for r in sweep if r["eligible"]]
        chosen=max(possible,key=lambda r:(r["token_reduction"],r["threshold"])) if possible else None
        write(a.out,dict(calibration_sha256=sha(a.manifest),draft_revision=score_file["draft_revision"],
                         method="32-token span selection; smallest rate with required normalized score mass",
                         sweep=sweep,chosen=chosen,source_sha256=sha(__file__)))
        print("CALIBRATED",chosen,flush=True)
        return
    frozen=json.loads(a.frozen.read_text())
    if not frozen["chosen"]:
        raise ValueError("No eligible calibration setting. Do not evaluate a cherry-picked threshold.")
    if sha(a.manifest)==frozen["calibration_sha256"] or score_file["draft_revision"]!=frozen["draft_revision"]:
        raise ValueError("Adaptive evaluation needs new prompts and the same drafter.")
    chosen=[select(pool[r["id"]],frozen["chosen"]["threshold"]) for r in manifest["rows"]]
    for rate,mass,row in chosen:
        row["adaptive_mass"]=mass
        row["fallback"]=rate==1
    write(a.out,{**manifest,"source_manifest_sha256":sha(a.manifest),"position_mode":"compact",
                 "adaptive_frozen_sha256":sha(a.frozen),"rows":[row for _,_,row in chosen]})


if __name__=="__main__":
    main()
