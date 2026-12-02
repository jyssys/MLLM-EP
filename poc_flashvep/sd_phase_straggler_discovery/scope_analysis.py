"""Join sampled CUDA work and NVML windows to recorded scheduler decisions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary
from .analyze import load, phase_intervals


def sampled_scopes(worker, start, end):
    steps, _ = phase_intervals(worker["geometry"], start, end)
    by_seq = {step["sequence"]: step for step in steps}
    groups = defaultdict(list)
    for scope in worker["events"]:
        step = by_seq.get(scope["iteration"])
        if step and scope["queries"] == step["prefill"] + step["decode"]:
            layout = "mixed" if step["prefill"] and step["decode"] else "prefill" if step["prefill"] else "decode"
            groups[layout, step["active_decode"], step["prefill"], scope["phase"]].append(scope["cuda_ms"])
    return [{"phase": phase, "active_decode": active, "prefill_rows": prefill, "operator": operator,
             "linked_events": len(samples), "cuda_ms": summary(samples)}
            for (phase, active, prefill, operator), samples in sorted(groups.items())]


def device_summary(path, start, stop):
    samples = defaultdict(list)
    for row in rows(path):
        if "begin_s" in row:
            span = min(row["end_s"], stop) - max(row["begin_s"], start)
            if span > 0:
                samples[row["uuid"]].append((span, row))
    reduced = {}
    for uuid, group in samples.items():
        metrics = sorted({key for _, row in group for key in row if key.endswith(("pct", "mib_s", "vram_B"))})
        out = {"seconds": sum(span for span, _ in group)}
        for metric in metrics:
            valid = [(span, row[metric]) for span, row in group if metric in row]
            out[metric] = sum(span * value for span, value in valid) / sum(span for span, _ in valid)
        reduced[uuid] = out
    return reduced


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("observations", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    output = []
    for capture in load(args.observations)["observations"]:
        folder = args.root / capture["epoch"] / "result"
        ledger = load(folder / (capture["case"] + "-observer.json"))
        if not any(records and "events" in records[0] for records in ledger.values()):
            continue
        start, end = capture["start_ns"], capture["end_ns"]
        result = {"epoch": capture["epoch"], "case": capture["case"], "evidence": capture["evidence"],
                  "guard_ratios": capture["guard_ratios"], "scopes": {}}
        for role, records in ledger.items():
            worker = records[0]
            if "events" in worker:
                stats = sampled_scopes(worker, start, end)
                if (worker["truncated"] or not stats) and worker["events"]:
                    result["evidence"] = "DIAGNOSTIC"
                result["scopes"][role] = {"all_cuda_scopes": len(worker["events"]), "groups": stats,
                                          "sample_stride": worker["sample_stride"]}
        sampled = folder / (capture["case"] + "_observer") / "gpu.jsonl"
        if sampled.is_file():
            result["hardware"] = device_summary(sampled, start / 1e9, end / 1e9)
        output.append(result)
    args.out.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
