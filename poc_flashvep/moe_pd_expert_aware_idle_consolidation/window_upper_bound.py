"""Check whether measured request-free intervals could fit actual assisted requests."""

import argparse
import json
from pathlib import Path

from ..moe_pd_prefill_heavy_idle_compute_discovery.motivation import gaps
from ..pd_resource_complementary_parallelism import analysis_native as native
from .reduce import count_slabs, interval_summary, jsonl


def analyze(root, body):
    designs = [("online-clean", f"native_{output}", f"fifo_{output}", output)
               for output in ("16", "32", "64", "128", "256", "natural")]
    designs.extend([
        ("recovery", "a_2_314_1", "b_2_314_2", "fixed16_n128_near"),
        ("recovery", "a_3_215_1", "b_3_215_2", "fixed16_n128_high"),
        ("online-persistence", "native_n512_before", "fifo_n512", "fixed16_n512"),
    ])
    designs.extend((epoch, f"native_{output}", f"fifo_{output}_cap2", f"{epoch}_{output}")
                   for epoch in ("control-packed", "control-packed-high") for output in (64, 128))
    data = {}
    for epoch, native_case, fifo_case, label in designs:
        cases = body["online"].get(epoch, {})
        if native_case not in cases or fifo_case not in cases:
            continue
        native_rows = jsonl(root / epoch / "online" / native_case / "requests.jsonl")
        if any(row["status"] != "OK" or row["execution"] != "PD_handoff" for row in native_rows):
            continue
        native_row = cases[native_case]
        begin, end = native_row["roi"]
        ready_proxy = count_slabs([(row["start"], row["p_finish"]) for row in native_rows], 2, begin, end)
        duration_ms = cases[fifo_case]["local_submit_to_last_ms"].get("p50")
        cuts = []
        for efficiency in (0, .02, .05, .10, 1.00):
            # Hold each original handoff and first token fixed. Even the 1.00 case
            # preserves Handoff/first-token occupancy. Native arrivals are exogenous
            # only for this counterfactual; the deployed FIFO can change them.
            envelope = [(r["d_submit"], r["first_token"] + (1 - efficiency)
                         * (r.get("d_stream_finish", r["finish"]) - r["first_token"]))
                        for r in native_rows]
            idle = native.intersection(gaps(native.union(envelope, begin, end), begin, end), ready_proxy)
            report = interval_summary(idle, end - begin)
            fits = (sum((right - left) * 1000 >= duration_ms for left, right in idle)
                    if duration_ms is not None else None)
            reports = {"removed_post_first_fraction": efficiency, "fit_actual_fifo_median_once": fits,
                       **report}
            cuts.append(reports)
        data[label] = {"p_proxy_observed": True, "local_service_p50_ms": duration_ms,
                       "native_requests": len(native_rows), "windows": cuts}
    return {"evidence": "OFFLINE_ORACLE", "method": "Fixed arrival/first-token counterfactual.",
            "runtime_readiness_forecast": "NOT_RUN", "cases": data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reduced", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = analyze(args.raw, json.loads(args.reduced.read_text()))
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
