"""Choose a static placement from measured calibration, then freeze the choice."""

import argparse
import json
from pathlib import Path
from time import perf_counter, time

from ..pdv_capacity_aware_placement.optimizer import save, sha


FAMILY = {"agg2":"agg","agg3":"agg","gen_v":"pd_v","pv_d":"pv_d","full":"full",
          "h2v1":"pd_v","h1v2":"pd_v","pv2_d":"pv_d","pv_d2":"pv_d"}
INITIAL = {"agg2","agg3","gen_v","pv_d","full","h2v1","pv_d2"}


def load(path):
    return json.loads(path.read_text())


def signature(reg):
    if len(reg["cells"])!=1:
        raise ValueError("Select from one representative workload per cold profile.")
    c = reg["cells"][0]
    return dict(pair=reg["pair"],dataset=reg["dataset"],gpus=reg["gpus"],
                deadline=reg["deadline"],agg_route=reg["agg_route"],warm=reg["warm"],
                qps=c["qps"],width=c["width"],gap=c["gap"])


def qualified(r):
    return bool(r["warm"]["qualified"] and r["warm"]["shape_jit_qualified"])


def rank(candidates, objective, *, initial_only=False):
    arms = [x for x in candidates if x["eligible_"+objective] and
            (not initial_only or x["initial"])]
    order = ("p95_ms",) if objective=="R" else ("tbt_p99_ms","tpot_p95_ms","ttft_p95_ms","p95_ms")
    rate = "verified_goodput" if objective=="R" else "i_pass"
    return sorted(arms,key=lambda r:(-r[rate], *(r[k] if r[k] is not None else float("inf")
                                                for k in order),r["layout"]))


def compare(report):
    """Compare a shared prefix. Earlier failed adaptive probes never win."""
    if report["scope"]!="COLLECTED_NATIVE_STATIC" or report["registration"]["mode"] not in ("profile","long"):
        raise ValueError("Only use new representative Native calibration to select a deployment.")
    first = perf_counter()
    reg = report["registration"]
    n = 128 if reg["mode"]=="profile" else reg["cells"][0]["n"]
    key = str(n)
    by = {r["case"]:r for r in report["arms"]}
    if len(by)!=len(report["arms"]):
        raise ValueError("Use one independent cold arm per concrete placement.")
    base = by.get("agg"+str(len(reg["gpus"])))
    accuracy_n = next((h for h in (key,"64") if base and h in base["common_prefix"] and qualified(base)), None)
    hashes = {r["common_prefix"][key]["sha256"] for r in by.values() if key in r["common_prefix"]}
    if len(hashes)>1:
        raise ValueError("The Native arms do not share the same calibration arrival/question prefix.")
    candidates = []
    for k in reg["layouts"]:
        r = by.get(k)
        entry = dict(layout=k,family=FAMILY[k],initial=k in INITIAL,eligible_R=False,eligible_I=False,
                     verified_goodput=None, i_pass=None, p95_ms=None, deadline_rate=None, reasons=[])
        if not r:
            entry["reasons"].append("NO_QUALIFIED_TRACE")
        else:
            fixed = r["common_prefix"].get(key)
            qa = r["common_prefix"].get(accuracy_n) if accuracy_n else None
            diff = (qa["accuracy"]-base["common_prefix"][accuracy_n]["accuracy"]) if qa else None
            entry.update(offered=r["service"]["n"], prefix_decision=r["profile_checkpoints"][-1]["action"],
                         stability=r["sustained"]["label"], raw_sha256=r["sha256"],
                         accuracy_delta=diff, accuracy_prefix_n=int(accuracy_n) if qa else None)
            if not qualified(r):
                entry["reasons"].append("WARM_OR_JIT")
            if not fixed:
                entry["reasons"].append("EARLY_FAILED_OR_INSUFFICIENT_COMPARABLE_PREFIX")
            if diff is None or diff < -.03:
                entry["reasons"].append("CALIBRATION_QUALITY_UNRESOLVED_OR_RAW_DROP")
            if r["sustained"]["label"] in ("UNSTABLE_OBSERVED","FAILURE_LIMITED"):
                entry["reasons"].append("OBSERVED_INSTABILITY_OR_FAILURE")
            if fixed:
                entry.update(p95_ms=fixed["p95_ms"], verified_goodput=fixed["common_verified_goodput"],
                             i_pass=fixed["i_joint"]/n, deadline_rate=fixed["on_time"]/n,
                             **{key:fixed[key] for key in ("ttft_p95_ms","tpot_p95_ms","tbt_p99_ms")})
                if not entry["reasons"]:
                    entry["eligible_R"] = entry["deadline_rate"]>=.90
                    entry["eligible_I"] = entry["i_pass"]>=.95
        candidates.append(entry)
    # Direct native comparison. There are no predicted work quantities.
    selection_start = perf_counter()
    fixed_family = {obj:rank(candidates,obj,initial_only=True) for obj in ("R","I")}
    ranked = {obj:rank(candidates,obj) for obj in ("R","I")}
    allocation_start = perf_counter()
    ratios = {}
    for obj in ("R","I"):
        ratios[obj] = {family:next((r["layout"] for r in ranked[obj] if r["family"]==family),None)
                       for family in sorted({r["family"] for r in candidates})}
    allocation_s = perf_counter()-allocation_start
    cpu = perf_counter()-first
    selected = {obj:rr[0]["layout"] if rr else None for obj,rr in ranked.items()}
    # Report small margins. The registry may request a separate longer
    # confirmation before freezing any choice.
    margin = {}
    for obj, rr in ranked.items():
        if len(rr)>=2:
            field = "verified_goodput" if obj=="R" else "i_pass"
            margin[obj]=dict(top=[r["layout"] for r in rr[:2]], rate_gap=rr[0][field]-rr[1][field],
                             p95_ratio=rr[0]["p95_ms"]/rr[1]["p95_ms"])
    return dict(candidates=candidates, selected=selected, best_with_initial_ratio={
                    obj:rr[0]["layout"] if rr else None for obj,rr in fixed_family.items()},
                best_ratio_per_family=ratios, margin=margin, cpu_total_s=cpu, ranking_prefix=n,
                cpu_selection_s=allocation_start-selection_start, cpu_worker_allocation_s=allocation_s,
                basis="Native calibration only. R=90% deadline verification. I=95% joint internal "
                      "TTFT, Decode, and 60s final. Raw paired-prefix accuracy floor is not statistical NI.")


def cost(report):
    lease, rows = report["lease"], report["arms"]
    if lease["started_epoch"] is None:
        raise ValueError("Unreserved attempts do not supply a measured calibration.")
    span = lease["experiment_ended_epoch"]-lease["started_epoch"]
    startup = sum(r["startup_s"] for r in rows)
    warm = sum(r["warm_client_s"] for r in rows)
    replay = sum(r["replay_s"] for r in rows)
    drain = sum(r["drain_s"] for r in rows)
    weight_times = [t["weight_load_s"] for r in rows for t in r["startup_by_worker"].values()
                    if "weight_load_s" in t]
    return dict(scope=report["registration"]["name"],wall_s=span,gpu_s=span*len(lease["gpus"]),
                startup_s=startup,warm_s=warm,replay_s=replay,drain_s=drain,
                logged_worker_weight_load_sum_s=sum(weight_times) if weight_times else None,
                workers_with_weight_load=len(weight_times),
                remaining_scope_s=span-startup-warm-replay-drain,
                submitted_recorded=sum(r["service"]["n"] for r in rows),
                candidates_attempted=len(report["case_receipts"]),candidates_with_trace=len(rows),
                missing_or_failed=report["failures"],
                checkpoint_cpu_s=sum(r["profile_decision_s"] for r in rows))


def lock(root, profile, longer=None):
    reports = [load(p) for p in (profile,longer) if p]
    reg = reports[0]["registration"]
    fp = signature(reg)
    if reg["mode"]!="profile":
        raise ValueError("Use the actual adaptive calibration as the first report.")
    for path, report in zip((p for p in (profile,longer) if p),reports,strict=True):
        identity = report["registration"]
        if signature(identity)!=fp or report["lease_sha256"]!=sha(root/"leases"/(identity["name"]+".json")):
            raise ValueError("Use a fully matched physical profile scope.")
        if path==longer and identity["mode"]!="long":
            raise ValueError("A follow-up must be the registered fixed long calibration.")
    selected = compare(reports[-1])
    audit = root/"workloads/split_audit.json"
    split_digest = sha(root/"workloads/split_receipt.json")
    if load(audit)["split_sha256"]!=split_digest:
        raise ValueError("Verify the actual question partitions before locking the deployment.")
    deployment = {}
    for obj, key in selected["selected"].items():
        if key:
            deployment[obj] = dict(layout=key, assignment=dict(zip(fp["gpus"],
                                reg["layouts"][key].split(","),strict=True)))
        else:
            deployment[obj] = None
    return dict(scope="LOCKED_STATIC_SELECTION",locked_epoch=time(),frame=fp,result=selected,
                static_deployment=deployment,
                initial_short=compare(reports[0]) if longer else None,
                profile_costs=[cost(r) for r in reports],data_split_sha256=split_digest,
                split_audit_sha256=sha(audit),
                profile_sha256={str(path):sha(path) for path in (profile,longer) if path},
                static_source_sha256={k:sha(Path(__file__).parent/k)
                                      for k in ("client.py","native.py","select.py","launch.py")})


def validate_final(root, args, gpus, deadline, sources):
    decision = load(args.decision)
    c = args.cell[0]
    expected = dict(pair=args.pair,dataset=args.dataset,gpus=list(gpus),deadline=deadline,
                    agg_route=args.agg_route,warm=args.warm,qps=c["qps"],width=c["width"],gap=c["gap"])
    if (decision["scope"]!="LOCKED_STATIC_SELECTION" or decision["frame"]!=expected or
            decision["data_split_sha256"]!=sha(root/"workloads/split_receipt.json") or
            decision["split_audit_sha256"]!=sha(root/"workloads/split_audit.json") or
            any(sha(Path(k))!=v for k,v in decision["profile_sha256"].items()) or
            any(sha(Path(__file__).parent/k)!=v for k,v in decision["static_source_sha256"].items())):
        raise ValueError("The deployment or selection input changed after the lock.")
    if not any(f"_{args.mode}_load512" in k for k in sources):
        raise ValueError("Use a disjoint final or confirmation manifest.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","profile","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--long",type=Path)
    a = p.parse_args()
    decision = lock(a.root,a.profile,a.long)
    save(a.out,decision)
    print(decision["frame"],decision["result"]["selected"],flush=True)


if __name__ == "__main__":
    main()
