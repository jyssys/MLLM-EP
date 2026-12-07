"""Create genuinely disjoint native quality and workload cohorts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from unicodedata import normalize

from ..pd_tts_salience_workload_reduction.quality import boxed
from ..pdv_capacity_aware_placement.cohorts import load_rows, revised
from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_feedback_aware_placement.workloads import convert, read


def key(q):
    q=normalize("NFKC",q).lower()
    q=re.sub(r"\\(?:left|right|displaystyle|textstyle|,|;|!| )","",q)
    q=re.sub(r"\\[dt]frac",lambda _:r"\frac",q)
    return sha256(re.sub(r"[\s$]","",q).encode()).hexdigest()


def rows(path):
    x=json.loads(path.read_text())
    return x.get("rows",[]) if isinstance(x,dict) else x


def excluded(roots, *, omit=()):
    used=set()
    sources={}
    skip={x.resolve() for x in omit}
    for root in roots:
        for p in sorted(root.glob("*.json")):
            if p.resolve() in skip:
                continue
            # Some stems may contain only a manifest hash index.
            records=rows(p)
            questions={key(r["question"]) for r in records if isinstance(r,dict) and isinstance(r.get("question"),str)}
            if questions:
                used|=questions
                sources[str(p)]=sha(p)
    return used,sources


def balance(bins,n,rng):
    values=[]
    for q in bins.values():
        rng.shuffle(q)
    while len(values)<n:
        active=[k for k in sorted(bins) if bins[k]]
        if not active:
            raise ValueError(f"Available distinct problems {len(values)} < {n}.")
        for k in active:
            values.append(bins[k].pop())
            if len(values)==n:
                break
    rng.shuffle(values)
    return values


def processbench(src,out,used,prefix="process"):
    source=rows(src)
    unique=defaultdict(list)
    for r in source:
        q=key(r["problem"])
        if q not in used and r["steps"] and -1<=r["label"]<len(r["steps"]):
            unique[q].append(r)
    rng=Random(785520)
    bins=defaultdict(list)
    for q,items in sorted(unique.items()):
        r=rng.choice(items)
        bins[r["label"]>=0].append(dict(question=r["problem"],steps=r["steps"],label=r["label"],
                                     id=str(r["id"]),question_sha256=q))
    order=balance(bins,min(220,len(unique)),rng)
    for name,subset in ((prefix+"_screen",order[:24]),(prefix+"_held",order[24:])):
        save(out/(name+".json"),dict(repo="Qwen/ProcessBench",revision=src.parent.name,
            source_sha256=sha(src),split=name,unique_questions=len(subset),rows=subset))
    return len(order)


def math(src,out,used, *, holdout=None):
    source=read(src)
    bins=defaultdict(list)
    for i,r in enumerate(source):
        if not r.get("problem"):
            continue
        q=key(r["problem"])
        if q in used:
            continue
        answer=r.get("answer") or boxed(r.get("solution",""))
        if answer is None or answer=="":
            continue
        used.add(q)
        level=str(r.get("level","0")).replace("Level ","")
        item=convert("pdvi_math",dict(r,answer=answer),i)
        item.update(level=level,normalized_question_sha256=q)
        bins[level].append(item)
    if holdout:
        split,n,seed=holdout
        sizes=((split,n),)
    else:
        seed=785531
        sizes=(("warm",64),("screen",80),("cal",128),("held",256),("confirm",192))
    order=balance(bins,sum(k for _,k in sizes),Random(seed))
    start=0
    for i,(split,n) in enumerate(sizes):
        tag=f"pdvi_math_{split}"
        chosen=revised(order[start:start+n],tag,seed+i)
        start+=n
        base=dict(repo="DigitalLearningGmbH/MATH-lighteval",revision=src.parent.parent.name,
            seed=seed+i,source_sha256=sha(src),split=split,level_counts=Counter(r["level"] for r in chosen),
            unique_questions=n,rows=chosen)
        save(out/(tag+".json"),base)
        if split in ("cal","held","confirm"):
            for nload in (512,1024):
                save(out/(f"{tag}_load{nload}.json"),dict(base,rows=load_rows(chosen,nload,seed+i+nload),
                    source_cohort_sha256=sha(out/(tag+".json"))))


def omni(src,out,used):
    """Use naturally harder problems and machine-checkable integer answers."""
    bins=defaultdict(list)
    for i,r in enumerate(read(src)):
        if not r.get("problem") or not re.fullmatch(r"[+-]?\d+",str(r.get("answer", "")).strip()):
            continue
        difficulty=float(r["difficulty"])
        if difficulty<4:
            continue
        q=key(r["problem"])
        if q in used:
            continue
        used.add(q)
        domain=str((r.get("domain") or ["Unclassified"])[0])
        bucket=(int(difficulty),domain.split(" -> ")[1] if " -> " in domain else domain)
        item=convert("pdvi_omni",r,i)
        item.update(difficulty=difficulty,domain=domain,normalized_question_sha256=q)
        bins[bucket].append(item)
    sizes=(("warm",32),("screen",64),("held",160))
    seed=786437
    order=balance(bins,sum(k for _,k in sizes),Random(seed))
    offset=0
    for i,(split,n) in enumerate(sizes):
        tag=f"pdvi_omni_{split}"
        group=revised(order[offset:offset+n],tag,seed+i)
        offset+=n
        save(out/(tag+".json"),dict(repo="KbsdJames/Omni-MATH",revision=src.parent.name,
            seed=seed+i,source_sha256=sha(src),split=split,unique_questions=n,
            eligibility="Difficulty >=4; scalar integer answer; normalized prior prompts excluded.",
            difficulty_counts=Counter(str(r["difficulty"]) for r in group),rows=group))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--process",type=Path)
    p.add_argument("--math",type=Path)
    p.add_argument("--math-api-hold",type=Path,help="Freeze a new panel before observing alternate API results.")
    p.add_argument("--math-frequency-hold",type=Path,help="Freeze distinct problems for the 4GPU frequency control.")
    p.add_argument("--omni",type=Path)
    p.add_argument("--process-prefix",default="process")
    p.add_argument("--exclude",type=Path,action="append",default=[])
    a=p.parse_args()
    if sum(map(bool,(a.process,a.omni,a.math_api_hold,a.math_frequency_hold)))!=1:
        p.error("Select exactly one ProcessBench, independent Omni-MATH, or alternate API frame.")
    a.out.mkdir(parents=True,exist_ok=a.math is None)
    used,prior=excluded(a.exclude)
    n_prior=len(used)
    if a.math_api_hold or a.math_frequency_hold:
        src=a.math_api_hold or a.math_frequency_hold
        split,n,seed=("api_held",256,790821) if a.math_api_hold else ("frequency_held",512,791850)
        math(src,a.out,used,holdout=(split,n,seed))
        stem=f"pdvi_math_{split}"
        save(a.out/(stem+"_receipt.json"),
             dict(prior_manifests=prior,excluded_unique_questions=n_prior,
                  source_sha256=sha(src),file_sha256=sha(a.out/(stem+".json")),unique_questions=n,
                  scope="NEW_LOCKED_ALTERNATE_API_CONFIRMATION_PANEL" if a.math_api_hold else
                  "NEW_LOCKED_FREQUENCY_CONTROL_PANEL"))
        return
    if a.omni:
        omni(a.omni,a.out,used)
        save(a.out/"pdvi_omni_receipt.json",dict(prior_manifests=prior,excluded_unique_questions=n_prior,
             files={p.name:sha(p) for p in a.out.glob("pdvi_omni_*.json")},
             scope="DISJOINT_HIGHER_DIFFICULTY_OMNI_SUBSET"))
        print(f"{n_prior} prior problems excluded; 256 distinct Omni-MATH problems registered.")
        return
    count=processbench(a.process,a.out,used,a.process_prefix)
    used.update(r["question_sha256"] for s in ("screen","held")
                for r in rows(a.out/(a.process_prefix+"_"+s+".json")))
    if a.math:
        math(a.math,a.out,used)
    receipt="split_receipt.json" if a.math else a.process_prefix+"_receipt.json"
    save(a.out/receipt,dict(prior_manifests=prior,excluded_unique_questions=n_prior,
                 process_unique=count,files={p.name:sha(p) for p in a.out.glob("*.json")},
                 scope="DISJOINT_DEVELOPMENT_AND_HELDOUT_SHA256_EXACT_NORMALIZED_PROMPTS"))
    print(f"{n_prior} prior problems excluded; {count} native ProcessBench problem groups.")


if __name__=="__main__":
    main()
