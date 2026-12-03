"""Grade declared answers. Keep branch, voting and any-correct metrics separate."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random
import re
from statistics import mean
import string

from ..pd_prefill_acceleration_composability.benchmark import percentile
from .serve import sha


def boxed(text):
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{",text))):
        start=match.end()
        depth=1
        for i in range(start,len(text)):
            depth+=(text[i]=="{")-(text[i]=="}")
            if depth==0:
                return text[start:i]
    return None


def canonical_math(value):
    result=value.strip().replace("\\left","").replace("\\right","").replace("\\dfrac","\\frac")
    result=re.sub(r"\s+|\\,|\\!|\\;", "", result).strip("$")
    if re.fullmatch(r"[+-]?\d+",result):
        return str(int(result))
    return result.rstrip(".")


def final_answer(text):
    # The prompt opens the thinking block. Do not grade an intermediate box inside it.
    if "</think>" not in text:
        return None
    visible=text.rsplit("</think>",1)[1]
    value=boxed(visible)
    if value is not None:
        return canonical_math(value)
    line=visible.strip().splitlines()[-1:] or [""]
    match=re.search(r"^(?:final answer|answer)\s*[:=]\s*(.*)",line[0],re.I)
    if match:
        return canonical_math(match[1])
    if re.fullmatch(r"\s*\$?[+-]?\d+\$?\.?\s*",line[0]):
        return canonical_math(line[0].strip().removesuffix("."))
    return None


@lru_cache(maxsize=4096)
def math_ok(pred,gold,symbolic):
    if pred is None:
        return False
    if pred==canonical_math(gold):
        return True
    if symbolic:
        from math_verify import LatexExtractionConfig, parse, verify
        truth=parse(f"$\\boxed{{{gold}}}$",extraction_config=[LatexExtractionConfig()],parsing_timeout=2)
        output=parse(f"$\\boxed{{{pred}}}$",extraction_config=[LatexExtractionConfig()],parsing_timeout=2)
        return bool(truth and output and verify(truth,output,timeout_seconds=2))
    return False


def normalize(text):
    words=text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b"," ",words).split()


def qa_pair(pred,gold):
    p,g=normalize(pred),normalize(gold)
    common=sum((Counter(p)&Counter(g)).values())
    if not p or not g:
        return float(p==g),float(p==g)
    f1=2*common/(len(p)+len(g))
    return f1,float(p==g)


def load_gzip(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def qa_rows(manifest,result):
    expected={r["id"]:r for r in manifest["rows"]}
    val=[]
    for row in result["rows"]:
        ref=expected[row["id"]]
        if row["status"]!="OK" or not row["branches"]:
            guess=""
            ok=False
        else:
            guess=row["branches"][0]["text"]
            ok=True
        refs=ref["answer"]
        scores=[qa_pair(guess,x) for x in refs] if ok else [(0,0)]
        val.append(dict(id=row["id"],task=row["task"],f1=max(s[0] for s in scores),
                        em=max(s[1] for s in scores),candidate_tokens=row["input_tokens"],
                        input_tokens=row["original_input_tokens"], status=row["status"],
                        natural_length=len(row["branches"][0]["token_ids"]) if ok else 0,
                        cap_hit=bool(ok and row["branches"][0]["finish_reason"]=="length")))
    return val


def reason_rows(manifest,result,symbolic):
    references={r["id"]:r for r in manifest["rows"]}
    assessments=[]
    for row in result["rows"]:
        label=str(references[row["id"]]["answer"])
        guesses=[final_answer(b["text"]) for b in row["branches"]]
        valid=[guess for guess in guesses if guess is not None]
        votes=Counter(valid)
        winner=votes.most_common(1)[0][0] if votes else None
        correctness=[math_ok(g,label,symbolic) for g in guesses]
        finished=row["status"]=="OK"
        assessments.append(dict(id=row["id"],task=row["task"],status=row["status"],
                                branches=len(guesses),parsed=len(valid),answers=guesses,
                                correct_branches=sum(correctness), pass_at_n=finished and any(correctness),
                                majority=finished and math_ok(winner,label,symbolic),
                                agreement=(max(votes.values())/len(guesses)) if votes else 0))
    return assessments


def paired_ci(values,seed=687101):
    rng=random.Random(seed)
    if not values:
        return None
    groups=defaultdict(list)
    for r in values:
        groups[r["task"]].append(r["delta"])
    sampled=[]
    for _ in range(3000):
        sampled.append(mean(x for g in groups.values() for x in rng.choices(g,k=len(g))))
    return [percentile(sampled,.025),percentile(sampled,.975)]


def grade(a):
    manifest=json.loads(a.manifest.read_text())
    if a.kind=="qa":
        base=qa_rows(manifest,load_gzip(a.baseline)) if a.baseline else None
        indexed={r["id"]:r for r in base} if base else None
    reports, compact=[],[]
    for p in a.results:
        result=load_gzip(p)
        if not result["rows"]:
            reports.append({"arm":p.stem,"status":"FAILED_EXECUTION"})
            continue
        arm=p.name.removesuffix(".json.gz")
        full = sha(a.manifest)
        if a.kind=="reason":
            if full!=result["manifest_sha256"]:
                raise ValueError(f"Prompt manifest mismatch: {p}")
            rows=reason_rows(manifest,result,a.symbolic)
            base_row=dict(arm=arm,kind=a.kind,scope="MEASURED_OFFLINE",symbolic=a.symbolic,
                          majority=mean(r["majority"] for r in rows),pass_at_n=mean(r["pass_at_n"] for r in rows),
                          sample_accuracy=sum(r["correct_branches"] for r in rows)/max(1,sum(r["branches"] for r in rows)),
                          answer_agreement=mean(r["agreement"] for r in rows),
                          parsed=sum(r["parsed"] for r in rows),n=len(rows),details=rows)
            reports.append(base_row)
        else:
            rows=qa_rows(manifest,result)
            task_scores={v:mean(r["f1"] for r in rows if r["task"]==v) for v in sorted({r["task"] for r in rows})}
            reduced=1-sum(r["candidate_tokens"] for r in rows)/sum(r["input_tokens"] for r in rows)
            entry=dict(arm=arm,kind=a.kind,scope="MEASURED_OFFLINE",n=len(rows),fail=sum(r["status"]!="OK" for r in rows),
                       f1=mean(r["f1"] for r in rows),em=mean(r["em"] for r in rows),
                       task_f1=task_scores,token_reduction=reduced,details=rows)
            if indexed:
                if set(indexed)!={r["id"] for r in rows}:
                    raise ValueError(f"Paired request IDs differ: {p}")
                paired=[{"task":r["task"],"delta":r["f1"]-indexed[r["id"]]["f1"]} for r in rows]
                entry["f1_delta"]=mean(x["delta"] for x in paired)
                entry["f1_delta_ci95"]=paired_ci(paired)
                entry["task_delta"]={task:mean(x["delta"] for x in paired if x["task"]==task) for task in task_scores}
            reports.append(entry)
        compact.append({k:v for k,v in reports[-1].items() if k!="details"})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(reports,indent=2)+"\n")
    if compact:
        cols=list(dict.fromkeys(k for line in compact for k in line))
        with a.out.with_suffix(".csv").open("w") as f:
            writer=csv.DictWriter(f,cols)
            writer.writeheader()
            writer.writerows(compact)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["reason","qa"])
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--results",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--symbolic",action="store_true")
    grade(p.parse_args())


if __name__=="__main__":
    main()
