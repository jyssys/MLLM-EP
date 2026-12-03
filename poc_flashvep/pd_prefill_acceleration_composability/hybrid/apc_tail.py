"""Locate client delivery gaps against native PD HTTP stage envelopes."""

import argparse
import json
from pathlib import Path

from ..benchmark import percentile


def timeline(results):
    rows = [row for row in results["rows"] if row["status"] == "OK" and row["token_times"]]
    send = sorted(row["emitter_send"] for row in rows)
    gaps = []
    for row in rows:
        for index, (first, last) in enumerate(zip(row["token_times"], row["token_times"][1:])):
            if first == last:
                continue
            neighbors = [other for other in rows if other is not row]
            gaps.append(dict(id=row["id"], predecessor_token=index + 1, gap_ms=(last-first)*1000,
                             other_d_submissions=[other["id"] for other in neighbors
                                                  if first <= other["emitter_send"] < last],
                             other_d_pre_first_overlaps=[other["id"] for other in neighbors
                                                        if other["emitter_send"] < last and first < other["token_times"][0]],
                             other_d_delivery_overlaps=[other["id"] for other in neighbors
                                                        if other["token_times"][0] < last and first < other["token_times"][-1]]))
    incoming = [(b-a)*1000 for a,b in zip(send,send[1:])]
    return {"n": len(rows), "d_submission_interarrival_ms": {key:percentile(incoming,q) for key,q in
            (("p05",.05),("p50",.50),("p95",.95))},
            "positive_delivery_gaps": len(gaps), "over_34ms": sum(gap["gap_ms"] > 34 for gap in gaps),
            "largest_gaps": sorted(gaps,key=lambda gap: gap["gap_ms"], reverse=True)[:12]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    off, on = [json.loads(path.read_text()) for path in (args.off,args.on)]
    if off["manifest_sha256"] != on["manifest_sha256"]:
        raise ValueError("The offered arrival trace and token contract must match")
    result = dict(evidence="TRACE_ANALYSIS", off=timeline(off), on=timeline(on),
                  scope="Client-monotonic envelopes, not actual D admission, batch size, GPU events or causality.")
    with args.output.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
