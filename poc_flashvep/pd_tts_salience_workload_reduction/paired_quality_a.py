"""Check paired seed identities and report prompt-level quality uncertainty."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from .quality import load_gzip, paired_ci


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--raw",nargs="+",type=Path,required=True)
    p.add_argument("--quality",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base=load_gzip(a.baseline)
    ref={r["id"]:r for r in base["rows"]}
    outcomes={r["arm"]:{v["id"]:v for v in r["details"]} for r in json.loads(a.quality.read_text())}
    grade=outcomes[a.baseline.name.removesuffix(".json.gz")]
    data=[]
    for path in a.raw:
        raw=load_gzip(path)
        if raw["manifest_sha256"]!=base["manifest_sha256"] or raw["arms"]["n"]!=base["arms"]["n"]:
            raise ValueError("Cannot pair different workloads or sample budgets")
        name=path.name.removesuffix(".json.gz")
        raw_rows={r["id"]:r for r in raw["rows"]}
        if set(ref)!=set(raw_rows):
            raise ValueError("Paired prompt identities differ")
        changes,tokens,shared=[],[],[]
        for ident,first in ref.items():
            other=raw_rows[ident]
            if (first["prompt_sha256"]!=other["prompt_sha256"] or
                    abs((first["scheduled"]-base["zero"])-(other["scheduled"]-raw["zero"]))>1e-6):
                raise ValueError("Prompt or release trace differs")
            baseline,candidate=grade[ident],outcomes[name][ident]
            changes.append(dict(id=ident,task=first["task"],
                                delta=int(candidate["majority"])-int(baseline["majority"])))
            if first["status"]!="OK" or other["status"]!="OK":
                continue
            for l,r in zip(first["branches"],other["branches"],strict=True):
                if (l["index"],l["seed"])!=(r["index"],r["seed"]):
                    raise ValueError("A branch seed moved to a different global branch index")
                tokens.append(l["token_ids"]==r["token_ids"])
                common=next((i for i,(x,y) in enumerate(zip(l["token_ids"],r["token_ids"])) if x!=y),
                            min(len(l["token_ids"]),len(r["token_ids"])))
                shared.append(common)
        data.append(dict(arm=name,scope="MEASURED_OFFLINE: paired prompt quality, not a server-start CI",
                         baseline=a.baseline.name,n_prompts=len(ref),same_token_sequences=sum(tokens),
                         branches=len(tokens),same_first_token=sum(n>0 for n in shared),
                         shared_prefix_tokens_median=median(shared) if shared else None,
                         majority_delta=mean(r["delta"] for r in changes),
                         majority_paired_prompt_ci95=paired_ci(changes),changes=changes))
    a.out.write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
