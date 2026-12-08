"""Index actual Native outcomes and retain failed and unmeasured scopes."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..budget_receipts import ledger


def read(path):
    return json.loads(path.read_text())


def run_index(root, indexes, budgets):
    raw = {}
    failures = []
    evidence = {}
    for index in indexes:
        report = read(index)
        evidence[str(index)] = sha(index)
        for r in report["runs"]:
            path = r["path"]
            if path in raw and r["sha256"] != raw[path]["raw_sha256"]:
                raise ValueError(f"Conflicting trace hashes: {path}.")
            raw[path] = dict(
                file=path, raw_sha256=r["sha256"], scope=r["experiment"],
                layout=r["case"], count=r["count"], unique_problems=r["unique_problems"],
                verified=r["verified"], correct=r["correct"],
                provenance={k:r.get(k) for k in ("gpus","qps","realized_qps","seed","pair",
                    "model","generator_rev","verifier_ckpt","verifier_rev","versions","dataset",
                    "manifest_sha256","ready_sha256","trace_key","algorithm","arrival_kind",
                    "width","fanout","rounds","verify_every","observed_search_mix")},
                deadline_completion=r.get("service_deadlines"),
                client_latency_ms={k:r.get(k+"_ms") for k in ("ttft","tpot","tbt","final")},
                native_sequence_counters=r.get("native"),
                engine_limits=r.get("engine_limits"),
                tp=dict(generator=r.get("gen_tp"),verifier=r.get("verifier_tp")),
                warm_receipt=r["warm"],
                measured_window_s=r.get("duration_s"),
                gpu_window_s_per_completion=r.get("gpu_seconds_per_complete"),
                qualified_warm=r["warm"].get("qualified"),
                qualified_jit=r["warm"].get("shape_jit_qualified"),
                stability=r["sustained"]["label"],
                measured_gpu_kernel_share="NOT_MEASURED",
            )
            if not r["warm"].get("qualified") or not r["warm"].get("shape_jit_qualified"):
                failures.append(dict(scope=r["experiment"], candidate=r["case"], file=path,
                    code="DIAGNOSTIC_WARM_OR_JIT", jit=r["warm"].get("jit_in_measurement", [])))
            if r["verified"] < r["count"]:
                failures.append(dict(scope=r["experiment"], candidate=r["case"], file=path,
                    code="INCOMPLETE_VERIFICATION_OR_ANSWER", n=r["count"]-r["verified"]))
        failures.extend({"code":"TRACE_READ_ERROR", **e} for e in report["errors"])

    for b in budgets["scopes"]:
        scope = b["scope"]
        if b["status"] != "COLLECTED" or b["exit_status"] not in (0, None):
            failures.append(dict(scope=scope, code=b["status"], file=b["src"], error=b.get("error")))
        for problem in b["failed_attempts"]:
            failures.append(dict(scope=scope, code="FAILED_PROFILING_PROBE", **problem))
        # TP and standard suites can report COLLECTED even when one client
        # failed. Keep that failure separate from Native setting feasibility.
        progress = root/scope/"progress.json"
        if not progress.is_file():
            continue
        doc = read(progress)
        evidence[str(progress)] = sha(progress)
        cases = doc if isinstance(doc, list) else doc.get("cases", [])
        for c in cases:
            if c["status"] != "COLLECTED":
                failures.append(dict(scope=scope, candidate=c["name"], code=c["status"],
                                     file=str(progress)))
            for client in c.get("clients", []):
                if client["status"] != 0:
                    path=root/scope/c["name"]/(client["name"]+".log")
                    failures.append(dict(scope=scope, candidate=c["name"],
                        code="NATIVE_CLIENT_EXIT", exit_status=client["status"],
                        command=client["command"], file=str(path),
                        sha256=sha(path) if path.is_file() else None))

    for scope in budgets["pending_unclosed_scopes"]:
        failures.append(dict(scope=scope, code="NO_CLOSED_LEASE", file=str(root/"jobs"/scope)))
    return dict(scope="NATIVE_EVIDENCE_INDEX", traces=list(raw.values()), failures=failures,
                input_sha256=evidence, reservation_totals=budgets["totals"],
                category_counts=Counter(x["code"] for x in failures),
                caveat="Failure rows can share a scope. Reservation time is not kernel-active time.")


def final_indexes(reports):
    rows=[]
    done=set()
    for report in reports:
        e=read(report)
        if e["scope"]!="MEASURED_NATIVE_HELD_OUT":
            raise ValueError("Use only locked held-out evaluations.")
        for c in e["cells"]:
            if c["experiment"] in done:
                raise ValueError(f"Duplicate final start: {c['experiment']}.")
            done.add(c["experiment"])
            for key,r in c["metrics"].items():
                q=r["paired_quality"]
                ci=q["ci95"] or [None,None]
                rows.append(dict(
                    experiment=c["experiment"], family=c["family"], pair=c["pair"],
                    gpus=len(c["gpus"]), qps=c["qps"], n=r["count"], deadline_s=c["deadline"],
                    search=c["algorithm"], width=c["width"], interval=c["interval"],
                    layout=key, qualified_warm=r["qualified_warm"], eligible=r["eligible"],
                    sustained_eligible=r["sustained_eligible"], stability=r["stability"],
                    on_time=r["on_time"], verified=r["verified"], correct=r["correct"],
                    p95_ms=r["p95_ms"], p99_ms=r["final_p99_ms"],
                    completion_goodput_common=r["goodput"],
                    completion_goodput_registered=r["goodput_registered"],
                    correct_goodput_common=r["correct_goodput_common"],
                    correct_goodput_registered=r["goodput_correct_registered"],
                    gpu_window_s_per_completion=r["gpu_seconds_per_answer"],
                    gpu_window_s_per_correct=(r["duration_s"]*len(c["gpus"])/r["correct"]
                                              if r["correct"] else None),
                    decode_pass=r["decode_pass_rate"], unique_paired=q["unique_paired"],
                    accuracy_difference=q["mean_delta"], accuracy_ci_lower=ci[0],
                    accuracy_ci_upper=ci[1], noninferior=q["establishes_noninferiority"],
                    raw_sha256=r["sha256"], file=r["source"], evaluation_sha256=sha(report),
                ))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--runs",type=Path,action="append",default=[])
    p.add_argument("--heldout",type=Path,action="append",default=[])
    a=p.parse_args()
    # Snapshot closed leases once, so validation and attribution agree.
    budgets=ledger(a.root)
    data=run_index(a.root,a.runs,budgets)
    rows=final_indexes(a.heldout)
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"evidence_receipts.json",data)
    save(a.out/"gpu_reservations.json",budgets)
    if rows:
        with (a.out/"locked_native_arms.csv").open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(len(data["traces"]),len(rows),data["category_counts"])


if __name__=="__main__":
    main()
