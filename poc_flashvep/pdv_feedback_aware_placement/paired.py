"""Compare held-out starts using matched seeds and prompt-cluster quality intervals."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .probe import load,write
from .summarize import corrected_gate, ready_for


def pair(vec_a,vec_b,rng,n=6000):
    a,b=map(np.asarray,(vec_a,vec_b))
    if not np.all(b>0):
        return None
    draws=rng.integers(len(a),size=(n,len(a)))
    ratio=a[draws].mean(axis=1)/b[draws].mean(axis=1)
    return dict(ratio=float(a.mean()/b.mean()), ci95=list(map(float,np.quantile(ratio,[.025,.975]))),
                a_by_start=a.tolist(),b_by_start=b.tolist(), n_starts=len(a))


def summarize(root, pattern="held3_*/*/beam_semantic_q25.json.gz", gpu_block=False, by_case=False, include=()):
    arms=defaultdict(dict)
    files={path for glob in (pattern,*include) for path in root.glob(glob)}
    for file in sorted(files):
        d=load(file)
        cfg=json.loads(ready_for(file,d["settings"]["ready"]).read_text())
        key=file.parent.name if by_case else ",".join(cfg["layout"])
        seed=d["settings"]["arrival_seed"]
        pair_id=(seed,tuple(cfg["requested_gpus"])) if gpu_block else seed
        if pair_id in arms[key]:
            raise ValueError(f"Duplicate matching key for {key}: {pair_id}. Use --gpu-block or narrow the pattern.")
        arms[key][pair_id]=(file,d,cfg)
    out=[]
    for a,b in combinations(sorted(arms),2):
        seeds=sorted(arms[a].keys() & arms[b].keys())
        if not seeds:
            continue
        left,right=([d[arm][1] for arm in seeds] for d in (arms[a],arms[b]))
        if by_case and any(arms[a][s][2]["layout"]!=arms[b][s][2]["layout"] for s in seeds):
            raise ValueError("A setting comparison must retain the same layout.")
        assert all(v["offsets_s"]==w["offsets_s"] for v,w in zip(left,right,strict=True))
        assert all([x["id"] for x in v["rows"]]==[y["id"] for y in w["rows"]] for v,w in zip(left,right,strict=True))
        ids=[x["id"] for x in left[0]["rows"]]
        if any([x["id"] for x in data["rows"]]!=ids for data in left[1:]):
            raise ValueError("Use separate prompt cohorts for the paired prompt-cluster interval.")
        for key in (a,b):
            assert len({arms[key][seed][2]["started_epoch"] for seed in seeds})==len(seeds)
        rng=np.random.default_rng(720221)
        diffs=np.asarray([[int(x.get("correct",False))-int(y.get("correct",False))
                           for x,y in zip(v["rows"],w["rows"],strict=True)]
                          for v,w in zip(left,right,strict=True)])
        prompt_delta=diffs.mean(axis=0)
        draws=rng.integers(len(prompt_delta),size=(6000,len(prompt_delta)))
        ci=np.quantile(prompt_delta[draws].mean(axis=1),[.025,.975])
        item=dict(candidate=a, baseline=b,seeds=[s[0] for s in seeds] if gpu_block else seeds,
                  pair_gpu_blocks=[s[1] for s in seeds] if gpu_block else None,
                  candidate_paths=[str(arms[a][s][0].relative_to(root)) for s in seeds],
                  baseline_paths=[str(arms[b][s][0].relative_to(root)) for s in seeds],
                  quality=dict(paired_pp=float(prompt_delta.mean()*100),ci95_pp=list((ci*100).astype(float)),
                               candidate_accuracy=[x["summary"]["accuracy"] for x in left],
                               baseline_accuracy=[x["summary"]["accuracy"] for x in right],
                               unique_prompts=int(len(prompt_delta)), draws=6000, margin_pp=-1),
                  decode=[[[d["summary"]["decode_pass"],d["summary"]["offered"]] for d in rs]
                          for rs in (left,right)])
        methods={"final_p95":lambda d:d["summary"]["time_to_vote_ms"]["p95"],
                 "ttft_p95":lambda d:d["summary"]["ttft_ms"]["p95"],
                 "tpot_p95":lambda d:d["summary"]["tpot_ms"]["p95"],
                 "tbt_p99":lambda d:d["summary"]["tbt_ms"]["p99"],
                 "strict_verified_gp":lambda d:corrected_gate(d)["verified_gp"],
                 "noninteractive_verified_gp":lambda d:corrected_gate(d)["noninteractive_verified_gp"]}
        for metric,fn in methods.items():
            xs,ys=[fn(x) for x in left],[fn(y) for y in right]
            item[metric]=None if None in xs+ys else pair(xs,ys,rng)
        out.append(item)
    return dict(evidence="MEASURED_ONLINE_HELD_REPEAT", pairs=out,
                latency_ci_unit="paired independent server starts; arithmetic mean of start-level quantiles",
                quality_ci_unit="paired problem clusters, reusing each problem's vector over matched starts")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pattern",default="held3_*/*/beam_semantic_q25.json.gz")
    p.add_argument("--include",action="append",default=[],help="Add a matched receipt pattern to the same comparison.")
    p.add_argument("--gpu-block",action="store_true",help="Pair separately within each physical GPU set.")
    p.add_argument("--by-case",action="store_true",help="Compare setting labels within the same layout.")
    a=p.parse_args()
    write(a.out,summarize(a.root,a.pattern,a.gpu_block,a.by_case,a.include))


if __name__=="__main__":
    main()
