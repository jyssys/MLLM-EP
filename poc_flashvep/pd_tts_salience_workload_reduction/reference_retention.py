"""Post hoc check of literal reference coverage, never a selector input."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from .quality import normalize
from .serve import sha


def contains(haystack,needle):
    return (" "+" ".join(needle)+" ") in (" "+" ".join(haystack)+" ")


def analyze(full,packed,quality,tok):
    baseline,candidate=({r["id"]:r for r in arm["details"]} for arm in quality)
    compressed={r["id"]:r for r in packed["rows"]}
    out=[]
    for row in full["rows"]:
        lo,hi=row["context_span"]
        match=compressed[row["id"]]
        if match["original_prompt_sha256"]!=row["prompt_sha256"]:
            raise ValueError("Frozen prompt hashes differ")
        position=[i for i in match["kept_original_positions"] if lo<=i<hi]
        groups=[[v for _,v in group] for _,group in itertools.groupby(enumerate(position),lambda x:x[1]-x[0])]
        whole=normalize(tok.decode(row["prompt"][lo:hi]))
        spans=[normalize(tok.decode(row["prompt"][branch[0]:branch[-1]+1])) for branch in groups]
        refs=[normalize(s) for s in row["answer"]]
        multi=[s for s in refs if len(s)>=2]
        visible=[ref for ref in multi if contains(whole,ref)]
        stays=any(contains(span,ref) for span in spans for ref in visible)
        status="retained" if stays else "removed" if visible else "no_literal_multiword_match"
        out.append(dict(task=row["task"],id=row["id"],literal_reference=status,
                        full_f1=baseline[row["id"]]["f1"],candidate_f1=candidate[row["id"]]["f1"],
                        delta=candidate[row["id"]]["f1"]-baseline[row["id"]]["f1"]))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("full","packed","quality","model","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    full,packed,quality=(json.loads(x.read_text()) for x in (a.full,a.packed,a.quality))
    if packed["source_manifest_sha256"]!=sha(a.full):
        raise ValueError("Input cohorts differ.")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    rows=analyze(full,packed,quality,tok)
    groups=defaultdict(list)
    for row in rows:
        groups[(row["task"],row["literal_reference"])].append(row["delta"])
        groups[("all",row["literal_reference"])].append(row["delta"])
    data=dict(scope="DIAGNOSTIC, retrospective and descriptive. A literal multi-word answer is not "
                    "necessarily supporting evidence. Missing literal matches are not proof of missing evidence.",
              summaries=[dict(task=task,literal_reference=key,n=len(values),mean_delta=mean(values))
                         for (task,key),values in sorted(groups.items())],rows=rows)
    a.out.write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
