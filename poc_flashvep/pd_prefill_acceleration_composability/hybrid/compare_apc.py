"""Audit a matched four-arm repeated-prefix APC screen."""

import argparse
import json
from pathlib import Path

from .compare import accum, connector_deltas


def matched_token_count(reference, candidate):
    ref = {row["id"]: row for row in reference["rows"]}
    test = {row["id"]: row for row in candidate["rows"]}
    if not ref or set(ref) != set(test):
        raise ValueError("APC comparison has unmatched requests")
    return sum(ref[key]["status"] == test[key]["status"] == "OK" and
               ref[key]["prompt_sha256"] == test[key]["prompt_sha256"] and
               ref[key]["output_ids"] == test[key]["output_ids"] for key in ref)


def cache_deltas(run):
    fields = ("prefix_cache_queries", "prefix_cache_hits", "external_prefix_cache_queries", "external_prefix_cache_hits")
    result = {}
    for role, _ in run["servers"]:
        result[role] = cache = {}
        for key in fields:
            name = f"vllm:{key}_total"
            after = accum(run["metrics_after"], name, role)
            cache[key] = (after - (accum(run["metrics_before"], name, role) or 0) if after is not None else None)
    return result


def summarize(runs):
    if len({run["manifest_sha256"] for run in runs.values()}) != 1:
        raise ValueError("APC manifest SHA does not match")
    if not all(run["summary"] is not None for run in runs.values()):
        raise ValueError("At least one arm did not pass warmup")
    n = len(runs["agg_off"]["rows"])
    exact = {arm: matched_token_count(runs["agg_off"], run) for arm, run in runs.items()}
    match_within_pd = matched_token_count(runs["pd_off"], runs["pd_on"])
    p95 = {arm: run["summary"]["ttft_ms"]["p95"] for arm, run in runs.items()}
    return dict(evidence="MEASURED_ONLINE_SCREEN_SINGLE_START", matched_workload_requests=n,
                matched_to_agg_off=exact, matched_within_pd=match_within_pd,
                summaries={arm: run["summary"] for arm, run in runs.items()},
                cache_tokens={arm: cache_deltas(run) for arm, run in runs.items()},
                pd_nixl_delta={arm: connector_deltas(run) for arm, run in runs.items() if arm.startswith("pd_")},
                ttft_p95_speedup={role: p95[f"{role}_off"] / p95[f"{role}_on"] if p95[f"{role}_on"] else None
                                 for role in ("agg", "pd")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ("agg_off", "agg_on", "pd_off", "pd_on")
    for key in keys:
        parser.add_argument(f"--{key.replace('_', '-')}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = summarize({key: json.loads(getattr(args, key).read_text()) for key in keys})
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
