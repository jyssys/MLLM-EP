"""Join kernel activity to measured physical prefill and pure Decode ranges."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..moe_pd_prefill_heavy_idle_compute_discovery.motivation import expert_classification
from ..pd_resource_complementary_parallelism import analysis_native as native
from .reduce import distribution, jsonl


def evaluate(root):
    stats = json.loads((root / "activity_status.json").read_text())
    if stats["returncode"] or stats["dropped"] or stats["invalid"]:
        return {"evidence": "DIAGNOSTIC", "capture_complete": False, "integrity": stats}
    csv, = (root / "activity").glob("worker-*.csv")
    work = []
    for row in jsonl(root / "operator_ranges.jsonl"):
        metadata = {key: value for key, value in row.items()
                    if key in ("kind", "length", "batch_size", "grouping", "index", "prompt_indices")}
        for phase in ("prefix", "decode"):
            start, end = row[f"{phase}_span"]
            work.append((start, end, metadata | {"phase": phase}, defaultdict(list)))
    work.sort()
    index = 0
    for _, name, start, end in native.kernel_activity_events(csv, stats):
        # Activity callbacks can emit overlapping events out of order.
        while index + 1 < len(work) and work[index + 1][0] <= start:
            index += 1
        while index and work[index][0] > start:
            index -= 1
        left, right, _, families = work[index]
        if left <= start < right:
            families[expert_classification(name)].append((start, min(right, end)))
    spans = []
    groups = defaultdict(list)
    for start, end, metadata, families in work:
        union = native.union([event for times in families.values() for event in times], start, end)
        parts = {name: native.union(times, start, end) for name, times in families.items()}
        spans.append({
            **metadata, "time": [start, end],
            "active_cuda_ms": 1000 * native.duration(union),
            "family_metrics": {
                name: {
                    "events": len(families[name]),
                    "union_ms": 1000 * native.duration(intervals),
                    "exclusive_ms": 1000 * (native.duration(intervals) - native.duration(native.intersection(
                        intervals, native.union([i for other, values in parts.items() if other != name
                                                 for i in values], start, end)))),
                }
                for name, intervals in parts.items()
            },
        })
        kind = metadata["kind"]
        key = (f"pre/{metadata['length']}" if kind == "single" and metadata["phase"] == "prefix"
               else f"decode/{metadata['batch_size']}/{metadata.get('grouping', 'b1')}")
        if metadata["phase"] == "decode" or kind == "single":
            groups[key].append(spans[-1])
    summary = {}
    for key, cases in groups.items():
        labels = sorted({name for case in cases for name in case["family_metrics"]})
        summary[key] = {
            "active_cuda_ms": distribution(case["active_cuda_ms"] for case in cases),
            "operator_kernel_union_ms": {name: distribution(
                case["family_metrics"].get(name, {}).get("union_ms", 0) for case in cases)
                for name in labels},
        }
    return {"evidence": "DIAGNOSTIC", "capture_complete": True, "integrity": stats,
            "scoped_operator_union_summary": summary, "scoped_ranges": spans, "raw": native.receipt(csv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(args.root), indent=2) + "\n")


if __name__ == "__main__":
    main()
