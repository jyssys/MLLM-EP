"""Check that the historical burst experiment kept scorer work identical."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_feedback_aware_placement.summarize import metrics_delta


def audit(path):
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    by=defaultdict(list)
    for arm in raw["arms"]:
        rows=arm["rows"]
        group=[(r["input_tokens"],r["step_counts"]) for r in rows]
        inputs=sum(sum(r[0]) for r in group)
        candidate_count=sum(len(r[0]) for r in group)
        if inputs!=arm["offered_input_tokens"]:
            raise ValueError("Offered token total differs from the trace.")
        native=metrics_delta(arm)
        by[arm["rate_candidates_s"]].append(dict(
            trial=arm["trial"],mode=arm["mode"],input_shape_sha256=sha256(json.dumps(group).encode()).hexdigest(),
            input_tokens=inputs,offered=candidate_count,valid=arm["valid_candidates"],
            planned_span_s=arm["scheduled_horizon_s"],wall_span_s=arm["wall_end"]-arm["wall_start"],
            dispatch_span_s=max(r["v_submit"] for r in rows)-min(r["v_submit"] for r in rows),
            p95_ms=arm["latency_ms"]["p95"],paired_prm_score_mae=arm["paired_prm_score_mae"],
            shape_jit_events=len(arm["jit_in_measurement"]),native=native,
            unfinished_at_horizon=arm["unfinished_candidate_at_horizon"]))
    comparisons={}
    for rate,cells in by.items():
        even=[k["p95_ms"] for k in cells if k["mode"]=="even"]
        burst=[k["p95_ms"] for k in cells if k["mode"]=="burst"]
        comparisons[rate]=dict(trials=cells,exact_count_and_token_shape_matched=len(
                    {r["input_shape_sha256"] for r in cells})==1,
                    p95_ratio_median=median(burst)/median(even) if even and burst else None)
    return dict(scope="FIXED_REPLAY_HISTORICAL",source=str(path),sha256=sha(path),
                origin=raw["origin"],origin_sha256=raw["origin_sha256"],ready_sha256=raw["ready_sha256"],
                boundary=raw["boundary"],groups=comparisons,
                caveat="Input token lengths and ordered steps match. Scorer inputs share the recorded "
                       "source. One server start does not establish live placement benefit or GPU kernel demand.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,audit(a.source))


if __name__=="__main__":
    main()
