"""Keep compact, auditable measurements and the paths to the full Native traces."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copy2

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_uncertainty_aware_placement.budget_receipts import ledger
from .select import load, qualified
from .tables import tables


def concurrency(scopes):
    events = Counter()
    for r in scopes:
        if r["started_epoch"] is not None:
            events[r["started_epoch"]] += 1
            events[r["experiment_end_epoch"]] -= 1
    elapsed, active, last = Counter(), 0, min(events,default=0)
    for stamp, change in sorted(events.items()):
        elapsed[active] += stamp-last
        active += change
        last = stamp
    return dict(reservation_usages={str(n):seconds for n,seconds in sorted(elapsed.items())},
                max_concurrent_scopes=max((n for n in elapsed if elapsed[n]>0),default=0))


def manifest_index(root):
    work = root/"workloads"
    out = {}
    for stem, item in load(work/"split_receipt.json")["files"].items():
        path = work/(stem+".json")
        if sha(path)!=item["sha256"]:
            raise ValueError(f"Workload changed before archiving: {stem}.")
        rows = [{k:r[k] for k in ("id","seed","source_row","source_problem_id","normalized_question_sha256")
                 if k in r} for r in load(path)["rows"]]
        out[stem] = dict(**item,source=str(path),ordered_rows=rows)
    return out


def archive(root, out):
    use = ledger(root)
    if use["pending_unclosed_scopes"]:
        raise ValueError("Do not archive while GPU scopes are open.")
    if not use["totals"]["within_gpu_budget"]:
        raise ValueError("GPU reservations exceed the registered budget.")
    receipts, traces, failures, reports = [], [], [], []
    for lease in use["scopes"]:
        name = lease["scope"]
        reg = root/"design"/(name+".registration.json")
        summary = root/"review"/(name+".json")
        launch = root/"jobs"/name/"spawn.json"
        sources = [p for p in (reg, summary, launch, root/name/"progress.json") if p.is_file()]
        receipt = dict(name=name, status=lease["status"], sha256={str(p.relative_to(root)):sha(p)
                                                               for p in sources})
        if lease["status"]!="COLLECTED" or lease["exit_status"] not in (0,None):
            failures.append(dict(scope=name, reason=lease["status"],error=lease.get("error")))
        if not summary.is_file():
            failures.append(dict(scope=name, reason="NO_COLLECTOR_RECEIPT"))
            receipts.append(receipt)
            continue
        report = load(summary)
        if (report["registration_sha256"]!=sha(reg) or report["lease_sha256"]!=lease["sha256"]):
            raise ValueError(f"Receipt changed after collection: {name}.")
        reports.append(report)
        receipt.update(registered=report["registration"],case_receipts=report["case_receipts"])
        receipts.append(receipt)
        failures.extend(dict(scope=name,**f) for f in report["failures"])
        for arm in report["arms"]:
            if not qualified(arm):
                failures.append(dict(scope=name,layout=arm["case"],cell=arm["arm"],reason="WARM_OR_JIT"))
            if arm["service"]["verified"]!=arm["service"]["n"]:
                failures.append(dict(scope=name,layout=arm["case"],cell=arm["arm"],
                    reason="UNVERIFIED_OR_INCOMPLETE",
                    count=arm["service"]["n"]-arm["service"]["verified"],raw_failures=arm["failure_types"]))
            traces.append({k:arm[k] for k in ("path","sha256","experiment","case","arm","mode","trace_key",
                "gpus","count","unique_problems","generator_rev","verifier_rev","versions","warm",
                "engine_limits","native","nixl","length","startup_s","startup_by_worker","service",
                "sustained","failure_types","profile_checkpoints")})
    if not reports:
        raise ValueError("No closed Native report.")
    out.mkdir(parents=True,exist_ok=False)
    for rel in ("environment.json","snapshot_map.json","workloads/split_receipt.json",
                "workloads/split_audit.json","restore_ready.json"):
        path = root/rel
        if path.is_file():
            copy2(path,out/path.name)
    locks = out/"locks"
    locks.mkdir()
    for p in sorted((root/"design").glob("*.decision.json")):
        copy2(p,locks/p.name)
    for p in sorted((root/"review").glob("*.long_comparison.json")):
        copy2(p,locks/p.name)
    diagnostics = out/"diagnostics"
    diagnostics.mkdir()
    for pattern in ("*_quality_audit.json","*_interactive_audit.json"):
        for p in sorted((root/"review").glob(pattern)):
            copy2(p,diagnostics/p.name)
    use["parallelism"] = concurrency(use["scopes"])
    save(out/"gpu_reservations.json",use)
    save(out/"workload_manifest_index.json",manifest_index(root))
    save(out/"evidence_receipts.json",dict(scope="NATIVE_STATIC_EVIDENCE",
        source_root=str(root),scopes=receipts,traces=traces,failures=failures,
        failure_types=Counter(f["reason"] for f in failures),
        evidence_boundary="Measured Native host and engine counters. GPU kernel active time NOT_MEASURED."))
    tables(reports,out/"tables")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    archive(a.root,a.out)


if __name__=="__main__":
    main()
