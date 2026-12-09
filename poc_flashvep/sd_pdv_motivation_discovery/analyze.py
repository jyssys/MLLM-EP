"""Audit Native serving, greedy tokens, and activity windows without imputing work."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import statistics

from ..pd_prefill_acceleration_composability.benchmark import percentile


def read(path):
    return json.loads(path.read_text())


def flat_metrics(snaps):
    out = {}
    for server in snaps:
        for line in server.get("lines", []):
            key, value = line.rsplit(maxsplit=1)
            try:
                out[(server["gpu"], key)] = float(value)
            except ValueError:
                pass
    return out


def counters(data):
    before = flat_metrics(data["metrics_before"])
    after = flat_metrics(data["metrics_after"])
    out = Counter()
    pos = Counter()
    for key, value in after.items():
        _, metric = key
        name = metric.split("{", 1)[0].removeprefix("vllm:")
        delta = value - before.get(key, 0)
        if name == "spec_decode_num_accepted_tokens_per_pos_total":
            m = re.search('position="(\\d+)"', metric)
            if m:
                pos[int(m[1])] += int(delta)
        elif name.endswith("_total") or name.startswith("nixl_") or name.endswith(("_sum", "_count")):
            out[name] += delta
    rounds = int(out["spec_decode_num_drafts_total"])
    proposed = int(out["spec_decode_num_draft_tokens_total"])
    accepted = int(out["spec_decode_num_accepted_tokens_total"])
    tail = [rounds] + [pos[i] for i in range(data["k"])] + [0]
    pmf = [a - b for a, b in zip(tail, tail[1:])] if rounds else []
    if any(n < 0 for n in pmf) or (pos and sum(pos.values()) != accepted):
        pmf = None
    return dict(rounds=rounds, proposed=proposed, accepted=accepted,
                acceptance=accepted / proposed if proposed else None,
                accepted_per_round=accepted / rounds if rounds else None,
                prefix_hist=pmf, counters=dict(out))


def greedy(data, reference):
    ref = {r["id"]: r for r in reference["rows"]}
    paired = exact = 0
    first = []
    for r in data["rows"]:
        prior = ref.get(r["id"])
        if prior is None or prior["status"] != "OK" or r["status"] != "OK":
            continue
        if r["prompt_sha256"] != prior["prompt_sha256"]:
            raise ValueError("Correctness pair differs in prompt")
        paired += 1
        x, y = prior["output_ids"], r["output_ids"]
        if x == y:
            exact += 1
        else:
            step = next((i for i, item in enumerate(zip(x, y)) if item[0] != item[1]),
                        min(len(x), len(y)))
            first.append(dict(id=r["id"], step=step, ar=x[step:step+1], tested=y[step:step+1]))
    return dict(paired=paired, exact=exact, first_divergences=first)


def perf(data):
    s = data["summary"]
    return dict(ttft_ms=s["ttft_ms"]["p95"], tpot_ms=s["tpot_ms"]["p95"],
                e2e_ms=s["e2e_ms"]["p95"], burst_p95_ms=s["inter_emission_ms"]["p95"],
                burst_p99_ms=s["inter_emission_ms"]["p99"],
                tok_s=s["output_tok_s"], req_s=s["completed_req_s"],
                goodput=s["slo_req_s"], slo_count=s["slo_count"], slo_attainment=s["slo_attainment"],
                completed=s["completed"], offered=s["offered"], committed=s["committed_tokens"],
                p_rpc_ms=s["p_http_ms"]["p95"], offered_rate=s["realized_offered_req_s"])


def compare_gate(clean0, active, clean1):
    data = [perf(row) for row in (clean0, active, clean1)]
    obs, drift = {}, {}
    for field in ("ttft_ms", "tpot_ms", "e2e_ms", "tok_s"):
        left, mid, right = (row[field] for row in data)
        if min(left, mid, right) <= 0:
            raise ValueError("Invalid paired observer metric")
        base = statistics.mean((left, right))
        obs[field] = mid / base - 1
        drift[field] = abs(left - right) / base
    same_tokens = all(greedy(active, other)["exact"] == data[0]["offered"]
                      for other in (clean0, clean1))
    return dict(observer_delta=obs, clean_delta=drift, same_tokens=same_tokens,
                passed=same_tokens and max(map(abs, obs.values())) <= .05
                and max(drift.values()) <= .05)


def sweep(active):
    events = defaultdict(Counter)
    for start, end, stage in active:
        if end <= start:
            continue
        events[start][stage] += 1
        events[end][stage] -= 1
    state, totals = Counter(), Counter()
    prior = None
    for t, changes in sorted(events.items()):
        live = sorted(k for k, v in state.items() if v > 0)
        if live:
            totals[live[0] if len(live) == 1 else "OVERLAP"] += t - prior
        state.update(changes)
        prior = t
    return dict(totals)


def device(path, data, include_segments=False, segment_window_ns=None):
    if not include_segments:
        return device_fast(path, data)
    trace = read(path.with_suffix(".ranges.json"))
    start_gpu, start_host = trace["clock_start"]
    end_gpu, end_host = trace["clock_end"]
    scale = (end_host - start_host) / max(1, end_gpu - start_gpu)
    zero = int(data["zero"] * 1e9)
    finish = int(max(row["done"] for row in data["rows"]) * 1e9)
    inv = {r["id"]: r for r in trace["ranges"]}
    def metadata() -> tuple[dict, list]:
        correlations = defaultdict(set)
        problems = []
        with path.open() as stream:
            for row in csv.DictReader(stream):
                kind = row["type"]
                if kind == "E":
                    correlations[int(row["corr"])].add(int(row["extra"]))
                elif kind == "Z" and any(int(row[k]) for k in ("start", "end", "extra")):
                    problems.append(row)
        return correlations, problems
    correlations, problems = metadata()
    valid_timestamps = 0
    kernels = []
    mem = []
    segments = []
    graph = Counter()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["type"] not in ("K", "M"):
                continue
            st, end = int(row["start"]), int(row["end"])
            if not 0 < st < end:
                valid_timestamps += 1
                continue
            st = max(zero, start_host + round((st - start_gpu) * scale))
            end = min(finish, start_host + round((end - start_gpu) * scale))
            if end <= st:
                continue
            corr = correlations.get(int(row["corr"]), set())
            rng = inv.get(next(iter(corr)), {}) if len(corr) == 1 else {}
            label = rng.get("label", "UNCLASSIFIED")
            shape = rng.get("shape")
            label = (shape or {}).get("stage", "UNCLASSIFIED") if label == "TARGET" else label
            if row["type"] == "K":
                graph["all"] += bool(int(row["graph"]))
                if label != "UNCLASSIFIED":
                    graph["attributed"] += bool(int(row["graph"]))
                kernels.append((st, end, label))
                if include_segments and (segment_window_ns is None or st-zero < segment_window_ns):
                    segments.append((st - zero, end - zero, label, rng.get("id")))
            else:
                mem.append((st, end, label, int(row["extra"]), int(row["graph"])))
    ns = sweep(kernels)
    duration = sum(ns.values())
    copies = Counter()
    for st, end, label, size, kind in mem:
        copies[(label, kind)] += size
    return dict(active_ns=ns, observed_busy=duration / (finish - zero),
                host_window_s=(finish-zero) / 1e9, kernel_records=len(kernels), graph=dict(graph),
                memcpy_bytes={f"{stage}:{kind}": n for (stage, kind), n in copies.items()},
                memcpy_union_ns=sweep((a, b, "copy") for a, b, *_ in mem).get("copy", 0),
                invalid_timestamps=valid_timestamps, trace_errors=problems,
                ranges=trace["ranges"] if include_segments else None,
                segments=segments if include_segments else None)


def device_fast(path, data):
    """Vectorized form of the same exclusive union for multi-million event captures."""
    import numpy as np

    meta = read(path.with_suffix(".ranges.json"))
    start_dev, start_host = meta["clock_start"]
    end_dev, end_host = meta["clock_end"]
    scale = (end_host-start_host)/max(1, end_dev-start_dev)
    origin = int(data["zero"]*1e9)
    finish = int(max(r["done"] for r in data["rows"])*1e9)
    fields = [("kind","S1"),("start","i8"),("end","i8"),("extra","i8"),
              ("corr","i8"),("stream","i8"),("device","i8"),("graph","i8")]
    raw = np.loadtxt(path, dtype=fields, delimiter=",", skiprows=1, ndmin=1)
    faults = raw[(raw["kind"]==b"Z") & ((raw["start"]!=0)|(raw["end"]!=0)|(raw["extra"]!=0))]
    ext = np.sort(raw[raw["kind"]==b"E"], order=["corr","extra"])
    events = raw[(raw["kind"]==b"K")|(raw["kind"]==b"M")]
    valid = (events["start"]>0)&(events["end"]>events["start"])
    invalid = int((~valid).sum())
    events = events[valid]
    start = np.maximum(origin, start_host+np.rint((events["start"]-start_dev)*scale).astype("i8"))
    stop = np.minimum(finish, start_host+np.rint((events["end"]-start_dev)*scale).astype("i8"))
    keep = stop>start
    events,start,stop = events[keep],start[keep],stop[keep]
    names = ["UNCLASSIFIED"]
    idx = np.zeros(len(meta["ranges"])+1,dtype=np.int32)
    for row in meta["ranges"]:
        lab = row["label"]
        if lab=="TARGET":
            lab = (row.get("shape") or {}).get("stage","UNCLASSIFIED")
        if lab not in names:
            names.append(lab)
        idx[row["id"]] = names.index(lab)
    labels = np.zeros(len(events),dtype=np.int32)
    if len(ext):
        low = np.searchsorted(ext["corr"],events["corr"],side="left").clip(0,len(ext)-1)
        high = (np.searchsorted(ext["corr"],events["corr"],side="right")-1).clip(0,len(ext)-1)
        ids = ext["extra"][low]
        match = ((ext["corr"][low]==events["corr"])&(ext["extra"][high]==ids)&
                 (ids>0)&(ids<len(idx)))
        labels[match] = idx[ids[match]]

    def merge(x,y):
        if not len(x):
            return x,y
        order=np.argsort(x,kind="stable")
        x, y = x[order], np.maximum.accumulate(y[order])
        cuts=np.flatnonzero(np.r_[True,x[1:]>y[:-1]])
        return x[cuts],y[np.r_[cuts[1:]-1,len(y)-1]]

    kernels=events["kind"]==b"K"
    boundaries=[]
    for i in range(len(names)):
        k=kernels&(labels==i)
        left,right=merge(start[k],stop[k])
        if len(left):
            boundaries.extend(((left,np.full(len(left),1<<i)),(right,np.full(len(right),-(1<<i)))))
    ns={}
    if boundaries:
        tms = np.concatenate([x[0] for x in boundaries])
        states = np.concatenate([x[1] for x in boundaries])
        order = np.argsort(tms,kind="stable")
        tms,states=tms[order],np.cumsum(states[order])[:-1]
        elapsed=np.diff(tms)
        for i,lab in enumerate(names):
            ms=int(elapsed[states==(1<<i)].sum())
            if ms:
                ns[lab]=ms
        overlap=int(elapsed[(states>0)&((states&(states-1))!=0)].sum())
        if overlap:
            ns["OVERLAP"]=overlap
    copies={}
    for i,lab in enumerate(names):
        val=events[(~kernels)&(labels==i)]
        for direction in np.unique(val["graph"]):
            copies[f"{lab}:{direction}"]=int(val["extra"][val["graph"]==direction].sum())
    left,right=merge(start[~kernels],stop[~kernels])
    graph=kernels&(events["graph"]!=0)
    return dict(active_ns=ns,observed_busy=sum(ns.values())/(finish-origin),
                host_window_s=(finish-origin)/1e9,kernel_records=int(kernels.sum()),
                graph=dict(all=int(graph.sum()),attributed=int((graph&(labels!=0)).sum())),
                memcpy_bytes=copies,memcpy_union_ns=int((right-left).sum()),
                invalid_timestamps=invalid,
                trace_errors=[{k:int(x[k]) for k in ("start","end","extra")} for x in faults],
                ranges=None,segments=None)


def demand(devices):
    by = Counter()
    for x in devices:
        by.update(x["active_ns"])
    total = sum(by.values())
    drafted = sum(by[k] for k in ("D", "D_INIT", "D_MIX", "D_FEATURE"))
    core = dict(P=by["P"], D=drafted, V=by["V"])
    shares = {k: x / total for k, x in core.items()} if total else {}
    regimes = []
    for role, share in shares.items():
        if share >= .5:
            regimes.append(role + "-heavy")
    if shares and all(.2 <= x <= .45 for x in shares.values()):
        regimes.append("balanced")
    for a, b in (("P", "D"), ("P", "V"), ("D", "V")):
        if shares and min(shares[a], shares[b]) >= .25 and shares[a] + shares[b] >= .75:
            regimes.append(a + "+" + b + "-heavy")
    return dict(kernel_union_ns=total, exclusive_ns=dict(by), core_shares=shares, regimes=regimes)


def capture(path, device_trace=False):
    results = sorted(path.glob("0*_1.json"))
    if not results:
        raise ValueError("No profiled cohort")
    prof = results[0]
    data = read(prof)
    gate = compare_gate(read(prof.with_name(prof.name.replace("_1.json", "_0.json"))), data,
                        read(prof.with_name(prof.name.replace("_1.json", "_2.json"))))
    traces = sorted(path.glob("gpu*.csv"))
    devices = {f.stem: device(f, data, device_trace) for f in traces}
    sections = demand(list(devices.values()))
    n = sections["kernel_union_ns"]
    unknown = sections["exclusive_ns"].get("UNCLASSIFIED", 0) / n if n else 1.
    qualified = (len(devices) == 2 and n and gate["passed"] and unknown <= .05
                 and not any(d["invalid_timestamps"] or d["trace_errors"] for d in devices.values()))
    return dict(evidence="QUALIFIED_GPU_ACTIVITY" if qualified else "DIAGNOSTIC_GPU_ACTIVITY",
                path=str(path), method=data["method"], layout=data["layout"], workload=data["workload"],
                k=data["k"], qps=data["qps"], gate=gate, devices=devices, unknown=unknown,
                demand=sections, committed=data["summary"]["committed_tokens"],
                completed=data["summary"]["completed"], acceptance=counters(data))


def collect(root):
    perf_rows, failures, profiles, correctness, bins = [], [], [], [], []
    ref = {}
    paths = sorted(root.glob("runs/*/*/[0-9]*_0.json"))
    for path in paths:
        x = read(path)
        if x["method"] == "ar" and x["summary"] and x.get("split") == "screen":
            ref.setdefault((x["workload"], x["layout"], x["qps"], x["arrival_seed"]), x)
    for path in paths:
        x = read(path)
        if not x["summary"]:
            failures.append(dict(path=str(path), status=x["status"],
                                 errors=sorted(set(row.get("error", "") for row in x["warmups"]))))
            continue
        p = perf(x)
        c = counters(x)
        arm = path.parents[1].name
        native = not bool(list(path.parent.glob("*_1.json")))
        plan = read(path.parent / "plan.json")
        perf_rows.append(dict(arm=arm, source=str(path.relative_to(root)), workload=x["workload"],
                              split=x["split"], method=x["method"], k=x["k"], layout=x["layout"],
                              producer_spec=plan.get("producer_spec", False), qps=x["qps"],
                              gpu=",".join(str(s["gpu"]) for s in plan["servers"]),
                              evidence=x["status"] if native else "CLEAN_INSTRUMENTED_CONTROL",
                              acceptance=c["acceptance"], rounds=c["rounds"], proposed=c["proposed"],
                              accepted=c["accepted"], accepted_per_round=c["accepted_per_round"],
                              prefix_hist=c["prefix_hist"],
                              nixl_bytes=c["counters"].get("nixl_bytes_transferred_sum"),
                              nixl_count=c["counters"].get("nixl_bytes_transferred_count"),
                              preemptions=c["counters"].get("num_preemptions_total"), **p))
        other = ref.get((x["workload"], x["layout"], x["qps"], x["arrival_seed"]))
        if other:
            correctness.append(dict(arm=arm, workload=x["workload"], layout=x["layout"], **greedy(x, other)))
        groups = defaultdict(list)
        for row in x["rows"]:
            a = row.get("speculative_decoding")
            if row["status"] != "OK" or not a or not row["output_ids"] or not a["num_draft_tokens"]:
                continue
            fraction = a["draft_acceptance_rate"]
            group = "low" if fraction < .10 else "high" if fraction >= .25 else "medium"
            committed = len(row["output_ids"])
            groups[group].append(dict(rate=fraction,
                rounds_per_commit=a["num_spec_steps"] / committed,
                drafts_per_commit=a["num_draft_tokens"] / committed))
        for name, values in sorted(groups.items()):
            bins.append(dict(arm=arm, layout=x["layout"], workload=x["workload"], group=name,
                             n=len(values), **{k:statistics.mean(y[k] for y in values) for k in values[0]}))
    for path in sorted(set(f.parent for f in root.glob("runs/*/*/gpu*.ranges.json"))):
        try:
            profiles.append(capture(path))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            profiles.append(dict(path=str(path), evidence="DIAGNOSTIC_UNPARSEABLE", error=str(exc)))
    return dict(performance=perf_rows, failures=failures, correctness=correctness, profiles=profiles,
                acceptance_groups=bins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = collect(a.root)
    if a.out is None:
        print(json.dumps(result, indent=2))
        return
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["performance"]:
        with (a.out / "online.csv").open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=list(result["performance"][0]), lineterminator="\n")
            w.writeheader()
            w.writerows(result["performance"])


if __name__ == "__main__":
    main()
