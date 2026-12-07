"""Audit a fixed-work Native feedback-edge intervention, not live search quality."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_dense_motivation.collect import jit_records
from .collect import raw
from .trace_audit import rpc, sweep


def describe(path):
    data = raw(path)
    if data["scope"] != "MEASURED_NATIVE_CONTROLLED_REPLAY_NATURAL_VERIFIER":
        raise ValueError("Only the frozen generative feedback control belongs here.")
    ready = Path(data["settings"]["ready"])
    if sha(ready) != data["ready_sha256"]:
        raise ValueError("Native placement receipt changed.")
    gpus = json.loads(ready.read_text())["requested_gpus"]
    spans = []
    direct_edges = 0
    v_overlap = []
    for row in data["rows"]:
        if row["status"] != "OK":
            raise ValueError("A failed request does not establish equal achieved work.")
        g = [(a, b) for x in row["generations"] for _, a, b in rpc(x)]
        v = [(x["v_submit"], x["v_ready"]) for x in row["verifications"]]
        a, b = row["scheduled"], row["done"]
        measured = sweep([("G", x, y) for x, y in g]+[("V", x, y) for x, y in v], a, b)
        spans.append(measured.get("cross_role_overlap", 0.))
        unique_v = sweep([("V", x, y) for x, y in v], a, b).get("V", 0.)
        v_overlap.append(max(0., sum(y-x for x, y in v)-unique_v))
        v_ids = {x["id"] for x in row["verifications"]}
        direct_edges += sum(bool(v_ids.intersection(x["parents"])) for x in row["dag"]
                            if x["phase"] == "controller")
    start = data["end_epoch"] - (max(x["done"] for x in data["rows"]) - data["zero"])
    files, records = jit_records(path.parent/"server", datetime.fromtimestamp(start).year)
    observed_jit = [x for x in records if start-1 <= x["epoch"] <= data["end_epoch"]]
    s = data["summary"]
    return dict(path=str(path), sha256=sha(path), source_sha256=data["source_sha256"],
                offsets_s=data["offsets_s"], ids=[x["id"] for x in data["rows"]],
                fixed_work=s["fixed_work"], layout=path.parent.name, edge_mode=data["settings"]["edges"],
                physical_gpus=gpus,
                offered=s["offered"], offered_qps_realized=s["offered_qps_realized"],
                final_p95_ms=s["time_to_vote_ms"]["p95"], v_group_p95_ms=s["v_http_ms"]["p95"],
                decode_pass=s["decode_pass"], direct_v_to_controller_edges=direct_edges,
                mean_g_v_host_overlap_s=mean(spans), mean_v_v_host_overlap_s=mean(v_overlap),
                reports_native_logs=files, jit_in_estimated_measurement=observed_jit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cells = [describe(a.scope/layout/(mode+".json.gz"))
             for layout in ("agg2", "gen_v") for mode in ("blocking", "g_overlap_only")]
    for key in ("source_sha256", "offsets_s", "ids", "fixed_work", "physical_gpus"):
        if not all(c[key] == cells[0][key] for c in cells):
            p.error(f"Workload identity differs: {key}.")
    u, v, x, y = [c["final_p95_ms"] for c in cells]
    save(a.out, dict(scope="FIXED_REPLAY_NOT_LIVE",cells=cells,
        dedicated_over_agg=dict(blocking=x/u, g_overlap_only=y/v),
        placement_ranking_changes=(x<u)!=(y<v), note="Overlap uses Host intervals. "
        "The modified DAG can release known generator work before receiving a score. "
        "No offline accuracy, persistent capacity, or placement optimum is inferred."))


if __name__ == "__main__":
    main()
