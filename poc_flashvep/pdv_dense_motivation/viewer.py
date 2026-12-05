"""Create a self-contained interactive view from matched native host traces."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from .paired import complete_warm


LAYOUTS = {
    "pdv/pdv": "Agg DP2", "pd/v": "PD/V", "p/dv": "P/DV", "pv/d": "PV/D",
    "pdv/pdv/pdv": "Agg DP3", "p/d/v": "Full PDV", "pd/pd/v": "Hybrid (PD)(PD)(V)",
}
RESUMED_SUITES = {
    "m1_bon4_two_gpu_load_agg_retry": "m1_bon4_two_gpu_load",
    "three_m1_screen_retry": "three_m1_online_screen",
    "m3_screen_split": "m3_screen_pair",
    "pilot_m1_pd_v": "pilot_m1",
    "pilot_m1_agg": "pilot_m1",
    "pilot_m1_split": "pilot_m1",
}


def group_key(row):
    """A common offered trace is not a common budget or runtime configuration."""
    suite=row["experiment"]
    return f"{row['budget']}:{RESUMED_SUITES.get(suite,suite)}:{row['trace_key']}"


def clip_trace(raw, rows):
    zero = raw["zero"]
    spans = []
    dag = {}
    verified=rows.get("outcomes",{}).get("verified_ids")
    verified=set(verified) if verified is not None else None
    # One model invocation can draw more than one RPC span. The event ID maps
    # the spans back to the same model invocation in the graph.
    for index, row in enumerate(raw["rows"]):
        def add(event, role, gpu, start, end, branch=None, blocking=False):
            if start is not None and end is not None and end >= start:
                spans.append([round(start-zero, 6), round(end-zero, 6), index, gpu,
                              role, event["id"], event.get("round"), branch, blocking])

        for g in row["generations"]:
            if g.get("p_gpu"):
                add(g, "P", g["p_gpu"][0], g.get("p_submit"), g.get("p_ready"), g["parent_branch"])
            elif g.get("d_gpu") and any(g["d_gpu"][0] == gpu and "p" in layout and "d" in layout
                                       for gpu, layout in zip(rows["gpus"], rows["layout"], strict=True)):
                add(g, "PD", g["d_gpu"][0], g.get("started"), g.get("ended"), g["parent_branch"])
                continue
            for stream in g["emissions"]:
                if stream.get("gpu"):
                    add(g, "D", stream["gpu"][0], stream.get("d_submit"), stream.get("d_ready"),
                        g["parent_branch"])
        for v in row["verifications"]:
            if v.get("v_gpu"):
                add(v, "V", v["v_gpu"][0], v.get("v_submit"), v.get("v_ready"),
                    ",".join(v["branches"]), bool(v.get("blocking")))
        dag[index] = dict(
            id=row["id"], at=round(row["scheduled"]-zero, 6), sent=round(row["sent"]-zero, 6),
            done=round(row["done"]-zero, 6), status=row["status"], correct=row.get("correct"),
            verified=row["id"] in verified if verified is not None else row.get("verified"),
            feedback_wait_ms=row.get("feedback_wait_ms"),
            events=[dict(id=x["id"], parents=x["parents"], round=x.get("round"), phase=x["phase"],
                         started=round(x["started"]-zero, 6),
                         ended=round(x["ended"]-zero, 6) if x.get("ended") is not None else None,
                         selected=x.get("selected"), branches=x.get("branches"),
                         blocking=x.get("blocking", False))
                    for x in row["dag"]])
    spans.sort()
    return dict(spans=spans, requests=dag)


def payload(raw_dir, records, policy):
    by_trace = defaultdict(dict)
    for row in sorted(records, key=lambda r: (r["startup_epoch"], r["path"])):
        layout = "/".join(row["layout"])
        if (layout not in LAYOUTS or row["scope"] == "FIXED_REPLAY"
                or max(row.get("gen_tp",1),row.get("verifier_tp",1))>1):
            continue
        if row["path"].split("/")[0].startswith(("profile", "controlled")):
            continue
        by_trace[group_key(row)].setdefault(layout, row)
    groups = []
    favored = dict(policy.get("favorables", {}))
    selected_keys = set(policy.get("trace_keys", ()))
    choices = []
    for key, layouts in by_trace.items():
        if len(layouts) < 2:
            continue
        first = next(iter(layouts.values()))
        if first["budget"] not in (2, 3):
            continue
        if first["budget"] == 3 and not {"pdv/pdv/pdv","p/d/v"} <= layouts.keys():
            continue
        if selected_keys and key not in selected_keys and first["trace_key"] not in selected_keys:
            continue
        choices.append((key, layouts))
    for layout, ident in favored.items():
        matches=[key for key,arms in choices if layout in arms and "pdv/pdv" in arms
                 and (key==ident or arms[layout]["trace_key"]==ident)]
        if ident not in matches and len(matches)==1:
            favored[layout]=matches[0]
        elif ident not in matches:
            raise ValueError(f"Select an unambiguous 2-GPU suite for the favorable example: {layout}, {ident}")
    # Limit the payload. With no explicit advisor selection, prefer complete
    # architecture coverage, warm receipts, larger N, then a fixed key order.
    limit = policy.get("max_traces", 10)
    pinned = set(favored.values())
    choices.sort(key=lambda pair: (pair[0] not in pinned, -len(pair[1]),
                                   -sum(complete_warm(x) for x in pair[1].values()),
                                   -next(iter(pair[1].values()))["count"], pair[0]))
    two = [x for x in choices if next(iter(x[1].values()))["budget"] == 2]
    three = [x for x in choices if next(iter(x[1].values()))["budget"] == 3]
    if two and three:
        chosen = two[:max(len(pinned),limit//2)] + three[:max(1,limit//2)]
    else:
        chosen = choices[:limit]
    for key, layouts in chosen:
        first = next(iter(layouts.values()))
        label = (f"{first['dataset']} · {first['algorithm']} B={first['width']} "
                 f"k={first['verify_every'] or 1} · {first['qps']:g} req/s · N={first['count']}")
        arms = {}
        for layout, row in layouts.items():
            with gzip.open(raw_dir/row["path"], "rt") as f:
                raw = json.load(f)
            arms[layout] = dict(
                title=LAYOUTS[layout], layout=row["layout"], gpus=row["gpus"], runtime=row["versions"],
                duration=row["duration_s"], path=row["path"], sha256=row["sha256"],
                offered=row["count"], completed=row["complete"], correct=row["correct"],
                verified=row["verified"], accuracy=row["accuracy"], time_to_final=row["final_ms"],
                throughput=row["complete_per_s"], deadlines=row["deadlines"], warm=complete_warm(row),
                offered_qps=row["qps"], realized_qps=row["realized_qps"],
                legacy_decode_pass=row["interactive"]["decode_pass"],
                jit_during_measurement=len(row["warm"].get("jit_in_measurement",[])),
                mean_engine_queue_ms={role:x["wall_histograms"]["queue"]["mean_ms"]
                                      for role,x in row["native"].items() if "queue" in x["wall_histograms"]},
                **clip_trace(raw, row),
            )
        groups.append(dict(key=key, trace_key=first["trace_key"], suite=first["experiment"],
                           budget=first["budget"], label=label, arms=arms,
                           model=first["model"].split("/snapshots/")[0].split("--")[-1],
                           verifier=first["verifier"], qps=first["qps"], size=first["count"]))
    for label, key in list(favored.items()):
        if not any(x["budget"] == 2 and x["key"] == key and label in x["arms"] and "pdv/pdv" in x["arms"]
                   for x in groups):
            raise ValueError(f"Claimed favorable example has no matched actual trace: {label}, {key}")
    return dict(groups=groups, favorable=favored, policy_note=policy.get("note", ""))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--policy", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.analysis.read_text())
    policy = json.loads(a.policy.read_text()) if a.policy else {}
    blob = json.dumps(payload(a.root, data["runs"], policy), separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer_template.html").read_text()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(template.replace("%%DATA%%", blob))
    print(f"{a.out}: {a.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
