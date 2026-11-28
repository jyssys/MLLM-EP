"""Read completed isolated Prefill runs and freeze strictly capacity-relative load."""

import argparse
import json
from pathlib import Path

from ..pd_resource_complementary_parallelism.analysis_native import summarize


LENGTH = {"p4k":4096, "p8k":8192, "p16k":16384, "p24k":24576, "p32k":32752}


def plan(root, runs):
    references = {}
    for run in runs:
        for path in sorted((root/run/"online").glob("*/run.json")):
            case = summarize(root,path)
            if case["ok"] != case["count"] or not case["complete_contract"]:
                continue
            key = case["case"]
            row = {"observed_req_s":case["request_throughput"],"input_tokens_s":case["prompt_tokens_per_s"],
                   "central_input_tokens_s":case["p_completion_roi_tokens_per_s"],"batch_tokens":case["batch_tokens"],
                   "path":case["path"], "offered_qps":case["qps"],"ok":case["ok"]}
            references.setdefault(key,[]).append(row)
    best = {key:max(rows,key=lambda row:row["observed_req_s"]) for key,rows in references.items()}
    cases = []

    def add(label, source, ref, fraction, profile=False):
        cases.append({"label":label, "source":source, "reference":ref, "fraction":fraction, "profile":profile,
                      "qps":round(best[ref]["observed_req_s"]*fraction,3)})

    add("moe_smoke", "8192x16-n8.json", "p8k", .6)
    add("moe_smoke_aa", "8192x16-n8.json", "p8k", .6)
    for key,length in LENGTH.items():
        fractions = (.6,.8,.9,1.,1.1,1.25) if key=="p16k" else (.8,1.1)
        for fraction in fractions:
            add(f"{key}_{round(fraction*100)}pct",f"{length}x16-n24.json",key,fraction)
    for output in (32,64,128):
        add(f"p16k_o{output}_80pct",f"16384x{output}-n24.json","p16k",.8)
    for fraction in (.8,1.,1.1):
        add(f"natural_{round(fraction*100)}pct","longx16-n24.json","pnatural",fraction)
    return {"scope":"Finite saturated Prefill throughput sets offered load. Stable capacity is assessed separately.",
            "references":references,"best":best,"sweep":cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--prefill",nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(plan(args.root,args.prefill),indent=2)+"\n")


if __name__ == "__main__":
    main()
