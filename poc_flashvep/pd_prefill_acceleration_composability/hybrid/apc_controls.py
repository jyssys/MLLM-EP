"""Summarize the native receiver-only and D-cap diagnostics."""

import argparse
import csv
import json
from pathlib import Path

from .apc_pd_repeat_stats import one_start
from .compare import connector_deltas
from .compare_apc import cache_deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    name = "apc16k_reuse.json"
    ref = json.loads((args.track / "agg032_off" / name).read_text())
    cases = {"both_off": "pd032_off", "both_on": "pd032_on", "d_only": "pd032_d_apc_only", "both_on_dcap1": "pd032_apc_dcap1"}
    values = {}
    for key, directory in cases.items():
        path = args.track / directory / name
        if not path.exists():
            values[key] = dict(status="NOT_RUN_OR_NOT_COMPLETE", path=str(path))
            continue
        run = json.loads(path.read_text())
        if run.get("summary") is None or run["summary"]["failed"]:
            values[key] = dict(status="FAILED_EXECUTION", path=str(path))
            continue
        values[key] = dict(status="MEASURED_ONLINE_DIAGNOSTIC", summary=one_start(path, ref, 0),
                           cache_tokens=cache_deltas(run), nixl_deltas=connector_deltas(run))
    with args.output.with_suffix(".json").open("x") as out:
        json.dump(values, out, indent=2, allow_nan=False)
        out.write("\n")
    rows = [dict(arm=key, **value["summary"]) for key,value in values.items() if "summary" in value]
    if rows:
        with args.output.with_suffix(".csv").open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
