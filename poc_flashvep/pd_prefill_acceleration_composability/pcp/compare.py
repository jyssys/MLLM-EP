#!/usr/bin/env python3
"""Verify matched requests and compare native PCP HTTP screens."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean


COUNTERS = (
    "nixl_bytes_transferred_sum", "nixl_bytes_transferred_count",
    "nixl_xfer_time_seconds_sum", "nixl_xfer_time_seconds_count",
    "nixl_post_time_seconds_sum", "nixl_post_time_seconds_count",
    "nixl_num_descriptors_sum", "nixl_num_descriptors_count",
    "nixl_num_failed_transfers_total", "nixl_num_kv_expired_reqs_total",
    "nixl_num_notifications_after_expiry_total",
    "request_queue_time_seconds_sum", "request_queue_time_seconds_count",
    "request_prefill_time_seconds_sum", "request_prefill_time_seconds_count",
    "request_decode_time_seconds_sum", "request_decode_time_seconds_count",
)


def counter_totals(snapshots):
    result = {}
    for snapshot in snapshots:
        values = result.setdefault(snapshot["role"], {})
        for line in snapshot.get("lines", []):
            metric, value = line.rsplit(maxsplit=1)
            name = re.split(r"[{ ]", metric, maxsplit=1)[0].removeprefix("vllm:")
            if name in COUNTERS:
                values[name] = values.get(name, 0.0) + float(value)
    return result


def crosscheck(reference, target):
    base_rows = reference["rows"]
    other_rows = target["rows"]
    if len(base_rows) != len(other_rows) or not base_rows:
        return {"status": "INELIGIBLE_REQUEST_COUNT", "reference": len(base_rows), "target": len(other_rows)}
    difference = []
    failed = []
    for base, other in zip(base_rows, other_rows, strict=True):
        identity = ("id", "prompt_sha256", "input_tokens", "expected_output_tokens", "natural")
        if (any(base[key] != other[key] for key in identity)
                or abs(base["scheduled"] - reference["zero"] - other["scheduled"] + target["zero"]) > 1e-6):
            raise ValueError(f"Different frozen request or arrival trace for {base['id']}")
        if base["status"] != "OK" or other["status"] != "OK":
            failed.append(base["id"])
            continue
        first = next((index for index, (a, b) in enumerate(zip(base["output_ids"], other["output_ids"]))
                      if a != b), None)
        if first is None and len(base["output_ids"]) != len(other["output_ids"]):
            first = min(len(base["output_ids"]), len(other["output_ids"]))
        if first is not None:
            difference.append({"id": base["id"], "first_difference_0based": first})
    return {"status": "MATCH" if not difference and not failed else "MISMATCH",
            "matched": len(base_rows) - len(difference) - len(failed),
            "failed": failed, "differences": difference}


def describe(evidence):
    before = counter_totals(evidence["metrics_before"])
    after = counter_totals(evidence["metrics_after"])
    amounts = {role: {key: value - before.get(role, {}).get(key, 0.0) for key, value in items.items()}
               for role, items in after.items()}
    rows = [row for row in evidence["rows"] if row["status"] == "OK"]
    rows_pd = [row for row in rows if "p_ready" in row]
    components = {}
    if rows_pd:
        terms = {"scheduled_to_p_submit_ms": ("scheduled", "p_send"),
                 "p_http_envelope_ms": ("p_send", "p_ready"),
                 "proxy_d_submit_gap_ms": ("p_ready", "emitter_send")}
        components.update({name: mean((row[end] - row[begin]) * 1000 for row in rows_pd)
                           for name, (begin, end) in terms.items()})
        components["d_http_to_first_envelope_ms"] = mean(
            (row["token_times"][0] - row["emitter_send"]) * 1000 for row in rows_pd)
    return {"status": evidence["status"], "summary": evidence["summary"],
            "counter_deltas": amounts, "mean_host_envelopes": components,
            "failed_rows": [{"id": row["id"], "error": row.get("error")} for row in evidence["rows"]
                            if row["status"] != "OK"],
            "failed_warmup": [{"id": row["id"], "error": row.get("error")} for row in evidence["warmups"]
                              if row["status"] != "OK"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="A0")
    parser.add_argument("--result", action="append", required=True, help="ARM=online0.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = {}
    for item in args.result:
        name, path = item.split("=", maxsplit=1)
        evidence[name] = json.loads(Path(path).read_text())
    result = {"metric_scope": "NIXL counters measure connector aggregates, not isolated CUDA or critical-path costs. "
                              "HTTP envelopes include queue, execution, and transport.",
              "reference": args.reference, "arms": {}}
    reference = evidence[args.reference]
    for arm, raw in evidence.items():
        result["arms"][arm] = describe(raw) | {"output_check": crosscheck(reference, raw)}
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as output:
            output.write(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
