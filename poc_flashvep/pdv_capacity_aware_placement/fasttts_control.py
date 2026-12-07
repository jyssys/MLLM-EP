"""Run a pinned upstream FastTTS library probe, outside the main online comparisons."""

import argparse
import gzip
import json
import logging
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


REVISION="1c01d54efe41d9b503895385fdbe08393fa2c513"
VERIFIER="peiyi9979/math-shepherd-mistral-7b-prm"
VERIFIER_REVISION="45dc0a3c9ec699b645085c098ed38dc99fba4617"


def float_list(value):
    if hasattr(value,"tolist"):
        value=value.tolist()
    if isinstance(value,(tuple,list)):
        return [x for row in value for x in float_list(row)]
    return [float(value)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("upstream","generator","manifest","warm_manifest","out"):
        p.add_argument("--"+k.replace("_","-"),type=Path,required=True)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--speculation",action="store_true")
    a=p.parse_args()
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if gpu not in tuple(map(str,range(8))):
        p.error("The official colocation probe must reserve one explicit physical GPU.")
    head=subprocess.check_output(["git","-C",str(a.upstream),"rev-parse","HEAD"],text=True).strip()
    if head!=REVISION:
        p.error("Use the pinned upstream source.")
    logging.basicConfig(level=logging.INFO)
    sys.path.insert(0,str(a.upstream))
    import torch
    import vllm
    from config import SearchConfig
    from fasttts import create_fasttts

    common=dict(dtype="bfloat16",gpu_memory_utilization=.43,seed=1553,tensor_parallel_size=1,
                max_model_len=4096,trust_remote_code=False,disable_log_stats=False)
    runner=create_fasttts(generator_vllm_config={**common,"model":str(a.generator)},
                          verifier_vllm_config={**common,"model":VERIFIER,"revision":VERIFIER_REVISION},
                          approach="beam_search",spec_beam_extension=a.speculation,
                          prefix_aware_scheduling=False,offload_enabled=False,max_tokens=768)
    cfg=SearchConfig(approach="beam_search",n=8,beam_width=4,num_iterations=4,
                     max_tokens=768,temperature=.6,agg_strategy="min")
    cases=json.loads(a.manifest.read_text())["rows"][:a.count]
    warm=json.loads(a.warm_manifest.read_text())["rows"][:2]
    result=dict(evidence="DIAGNOSTIC_UPSTREAM_LIBRARY_PROBE_NOT_ONLINE", upstream_commit=head,
                runtime=vllm.__version__,torch=torch.__version__,gpu=gpu,generator=a.generator.name,
                verifier=VERIFIER,verifier_revision=VERIFIER_REVISION,
                speculation=a.speculation,search=vars(cfg),rows=[],started=False)
    try:
        runner.initialize()
        result["started"]=True
        scores=runner.verifier.score(["What is 2 + 3?"],
                                     [["2 + 3 = 5.\n\nThus the answer is 5.",
                                       "2 + 3 = 9.\n\nThus the answer is 9."]])
        flat=float_list(scores)
        if len(flat)<2 or not all(isfinite(x) for x in flat):
            raise ValueError("Upstream verifier did not yield finite candidate step scores.")
        result["score_probe"]=flat
        for row in warm:
            runner.search([row["question"]],search_config=cfg)
        for row in cases:
            t=perf_counter()
            # search_single slices a top-level list by index zero. The
            # extension ledger is per iteration, not per problem.
            response=runner.search([row["question"]],search_config=cfg)
            result["rows"].append(dict(id=row["id"],wall_s=perf_counter()-t,response=response))
    except Exception as e:
        result["failure"]=f"{type(e).__name__}: {e}"
        raise
    finally:
        try:
            runner.shutdown()
        finally:
            a.out.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(a.out,"xt") as f:
                json.dump(result,f,default=lambda x:x.tolist(),ensure_ascii=False)


if __name__=="__main__":
    main()
