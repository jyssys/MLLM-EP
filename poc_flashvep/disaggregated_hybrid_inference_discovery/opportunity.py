"""Match online control requests and bound first-draft placements on recorded D gaps."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .analyze import inactive_intervals, quantile, rows


def online_pairs(root, native_epoch):
    grouped = defaultdict(list)
    for path in sorted(root.glob("*/result/*/run.json")):
        meta = json.loads(path.read_text())
        name = path.parent.name
        if name == "prime" or path.parent.parent.parent.name == "campaign-p-capacity":
            continue
        sample = rows(path.with_name("requests.jsonl"))
        grouped[meta["trace_sha256"], meta["qps"], meta["natural"]].append((path, sample))
    result = []
    for (digest, qps, natural), trials in grouped.items():
        baseline = next(((path, cases) for path, cases in trials
                         if path.parent.parent.parent.name == native_epoch and not path.parent.name.startswith("fifo_")), None)
        if baseline is None:
            continue
        reference = {row["id"]: row for row in baseline[1] if row["status"] == "OK"}
        for path, cases in trials:
            if path == baseline[0]:
                continue
            matched = [(row, reference[row["id"]]) for row in cases if row["status"] == "OK" and row["id"] in reference]
            assisted = [(row, ref) for row, ref in matched if row["execution"] == "D_local_prefill"]
            result.append({"evidence": "CORRECTNESS_ONLY", "arm": path.parent.name,
                           "epoch": path.parent.parent.parent.name, "native": baseline[0].parent.name,
                           "qps": qps, "natural": natural, "trace_sha256": digest, "matched": len(matched),
                           "exact_tokens": sum(a["tokens"] == b["tokens"] for a, b in matched),
                           "assisted": len(assisted), "assisted_exact_tokens": sum(a["tokens"] == b["tokens"] for a, b in assisted)})
    return result


def matched_first_block_pairs(root):
    contracts = {
        "campaign-early-smoke": [("cap_control_short", "early_cap_short")],
        "campaign-early-confirm": [
            ("cap_control_short", "early_cap_short"), ("cap_control_4k", "early_cap_4k"),
            ("cap_control_long", "early_cap_long"), ("fifo_medium", "adaptive_medium"),
            ("fifo_long", "adaptive_long"), ("fifo_natural", "adaptive_natural"),
        ],
        "campaign-early-quality": [
            ("cap_control_verbatim", "early_verbatim"), ("cap_control_verbatim", "adaptive_verbatim"),
            ("fifo_verbatim", "adaptive_verbatim"),
        ],
    }
    comparisons = [(epoch, left, epoch, right) for epoch, pairs in contracts.items() for left, right in pairs]
    comparisons.append(("campaign-early-apc-fifo", "fifo_medium_apc",
                        "campaign-early-apc-adaptive", "adaptive_medium_apc"))
    matched = []
    for control_epoch, left, candidate_epoch, right in comparisons:
        a, b = root / control_epoch / "result" / left, root / candidate_epoch / "result" / right
        if not all((path / "run.json").exists() for path in (a, b)):
            continue
        ar, br = [json.loads((path / "run.json").read_text()) for path in (a, b)]
        if any(ar[key] != br[key] for key in ("qps", "trace_sha256", "natural", "count", "apc")):
            raise ValueError("The compared open-loop cases differ")
        control = {row["id"]: row for row in rows(a / "requests.jsonl") if row["status"] == "OK"}
        candidates = [row for row in rows(b / "requests.jsonl") if row["status"] == "OK" and row["id"] in control]
        matched.append({
            "evidence": "CORRECTNESS_ONLY", "epoch": candidate_epoch, "control_epoch": control_epoch,
            "control": left, "candidate": right,
            "paired": len(candidates), "exact_tokens": sum(row["tokens"] == control[row["id"]]["tokens"] for row in candidates),
            "same_placement": sum(row["execution"] == control[row["id"]]["execution"] for row in candidates),
        })
    return matched


def greedy_calendar(jobs, gaps):
    placements = []
    free = sorted(gaps)
    for job in sorted(jobs, key=lambda item: (item["deadline"], item["arrival"], item["id"])):
        for i, (first, last) in enumerate(free):
            start = max(first, job["arrival"])
            finish = start + job["seconds"]
            if finish > min(last, job["deadline"]):
                continue
            placements.append(job | {"start": start, "finish": finish})
            free[i:i + 1] = [(a, b) for a, b in ((first, start), (finish, last)) if b > a]
            break
    return placements


def draft_calendar(root, physical):
    measurements = rows(physical)
    candidates = [row for row in measurements if row.get("mode") == "early_once" and row.get("block") == 4
                  and row.get("input") == 16384]
    if not candidates:
        return []
    by_geometry = defaultdict(list)
    for row in candidates:
        events = {event["name"]: event for event in row["events"]}
        by_geometry[row["output_budget"]].append(
            (events["early_propose"]["end_ns"] - events["draft_prefill"]["start_ns"]) / 1e9
        )
    records = []
    eligible_runs = {
        "campaign-native": "*_ar",
        "campaign-native-packed": "*_ar",
        "campaign-native-ngram-packed": "*_ngram",
    }
    for path in sorted(root.glob("campaign-native*/result/*/requests.jsonl")):
        epoch = path.parent.parent.parent.name
        name = path.parent
        if epoch not in eligible_runs or not name.match(eligible_runs[epoch]):
            continue
        if path.parent.name.startswith("fifo_") or not path.with_name("run.json").exists():
            continue
        requests = [row for row in rows(path) if row["status"] == "OK"]
        if not requests:
            continue
        n = len(requests)
        requests.sort(key=lambda row: row["arrival"])
        start, end = requests[n // 10]["arrival"], requests[-(n // 10) - 1]["arrival"]
        intervals = [(row["d_submit"], row["d_stream_finish"]) for row in requests if "d_stream_finish" in row]
        gaps = inactive_intervals(intervals, start, end)
        jobs = [(record, by_geometry[record["expected_output"]]) for record in requests
                if record["expected_output"] in by_geometry and record["input"] == 16384]
        costs = [value for _, evidence in jobs for value in evidence]
        for percent in (0.5, 0.95):
            work = [{"id": row["id"], "arrival": row["arrival"], "deadline": row["p_finish"],
                     "seconds": quantile(values, percent)} for row, values in jobs
                    if row["arrival"] >= start and row["p_finish"] <= end]
            packed = greedy_calendar(work, gaps)
            records.append({"evidence": "OFFLINE_ORACLE", "epoch": epoch,
                            "name": path.parent.name, "cost_quantile": percent,
                            "jobs": len(work), "packed": len(packed), "median_ms": quantile(costs, .5) * 1000 if costs else None,
                            "placed_seconds": sum(row["seconds"] for row in packed), "http_idle_seconds": sum(b - a for a, b in gaps),
                            "placements": packed})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", required=True, type=Path)
    parser.add_argument("--physical", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = {
        "pairs_against_native_v2": online_pairs(args.online, "campaign-native"),
        "pairs_against_packed_native_v1": online_pairs(args.online, "campaign-native-packed"),
        "matched_first_block_pairs": matched_first_block_pairs(args.online),
        "draft_calendar": draft_calendar(args.online, args.physical),
        "calendar_contract": (
            "Historical D HTTP intervals, actual future P finish and measured four-token draft quanta. "
            "Packing is a feasible greedy construction inside this optimistic proxy model. "
            "This trace excludes GPU kernels and transfer outside HTTP intervals, acceptance and feedback on arrivals."
        ),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
