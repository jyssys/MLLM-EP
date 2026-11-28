"""Archive reproducible Native MoE counter, request and clock receipts."""

import argparse
from pathlib import Path

from ..pd_resource_complementary_parallelism.archive_native import allowed,pack


def select(root, include_kineto):
    paths = {p for p in allowed(root,include_kineto) if p.suffix!=".log"}
    for name in ("environment.json","host_ready.json","stopped_burners.json","complete.json","failure.json"):
        path = root/"state"/name
        if path.is_file():
            paths.add(path.relative_to(root))
    for name in ("study_config.json","moe_layout.json","backend_facts.json","*_nixl_reads.json*","*_decode_calibration.json",
                 "D0_engine_metrics.jsonl","d_token_clock.jsonl","d_scheduler_trace.jsonl"):
        paths.update(path.relative_to(root) for path in (root/"online").glob(name) if path.is_file())
    for name in ("d_token_clock.jsonl","d_scheduler_trace.jsonl"):
        if (root/name).is_file():
            paths.add(Path(name))
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",nargs="+",required=True)
    args = parser.parse_args()
    if any(Path(epoch).name!=epoch or not (args.root/epoch/"state").is_dir() for epoch in args.epochs):
        parser.error("Use existing single-component epoch names")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pack(args.root,args.epochs,args.out,False,select=select)


if __name__ == "__main__":
    main()
