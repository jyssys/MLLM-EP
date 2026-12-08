"""Collect the native traces and the static profiling costs without changing them."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

from ..pdv_capacity_aware_placement import measure
from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_feedback_aware_placement.summarize import metrics_delta
from ..pd_tts_salience_workload_reduction.bench import summarize
from .client import interactive


def load(path):
    return json.loads(path.read_text())


def stats(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                p50=pct(values,.50), p95=pct(values,.95))


def native_tokens(raw):
    values = []
    for lane in metrics_delta(raw).values():
        if lane["role"] not in ("d","agg"):
            continue
        counts = [v for k,v in lane["counters"].items()
                  if k.split("{",1)[0]=="vllm:generation_tokens_total"]
        if not counts:
            return None
        values.extend(counts)
    return sum(values) if values else None


def startup_logs(server):
    result = {}
    patterns = {"weight_load_s":r"Loading weights took ([0-9.]+) seconds",
                "model_init_s":r"Model loading took [0-9.]+ GiB memory and ([0-9.]+) seconds",
                "graph_capture_s":r"Graph capturing finished in ([0-9.]+) secs"}
    for path in sorted(server.glob("gpu*.log")):
        text = path.read_text(errors="replace")
        result[path.stem] = {key:float(m[1]) for key,p in patterns.items() if (m:=re.search(p,text))}
    return result


def serving(rows, zero, deadline):
    """Use every offered request in the rates. Latency uses the completed rows."""
    on_time = [r for r in rows if measure.clean_verified(r) and r["final_ms"]<=deadline*1000]
    complete = [r for r in rows if r["status"]=="OK"]
    span = max(r["scheduled"] for r in rows)-zero
    duration = max(r["done"] for r in rows)-zero
    return dict(n=len(rows), completed=len(complete), verified=sum(measure.clean_verified(r) for r in rows),
                correct=sum(r.get("correct",False) for r in complete), deadline=deadline, on_time=len(on_time),
                correct_on_time=sum(r["correct"] for r in on_time), i_joint=sum(map(interactive, rows)),
                offer_span_s=span, drain_s=duration-span, duration_s=duration,
                p95_ms=pct([r["final_ms"] for r in complete],.95),
                common_verified_goodput=len(on_time)/(span+deadline),
                common_correct_goodput=sum(r["correct"] for r in on_time)/(span+deadline))


def digest_prefix(raw, n):
    items = [[r[k] for k in ("id","prompt_sha256","seed")] for r in raw["rows"][:n]]
    return sha256(json.dumps([items,raw["offsets_s"][:n]],sort_keys=True).encode()).hexdigest()


def one(args):
    root, path, reg, case, receipt, deadline, planned = args
    summary = measure.record(path,root)
    if summary is None:
        raise ValueError(f"Unrecognized Native trace: {path}.")
    with gzip.open(path,"rt") as f:
        raw = json.load(f)
    rows, job = raw["rows"], path.name.removesuffix(".json.gz")
    info = next(a for a in case["clients"] if a["name"]==job)
    if info["status"] != 0:
        raise ValueError("A nonzero Native client exit must not qualify.")
    if (summary["gpus"]!=reg["gpus"] or summary["layout"]!=reg["layouts"][case["name"]].split(",") or
            summary["gen_tp"]!=1 or summary["verifier_tp"]!=1 or summary["qps"]!=planned["qps"] or
            summary["width"]!=planned["width"] or summary["verify_every"]!=planned["gap"] or
            summary["seed"]!=planned["seed"] or summary["algorithm"]!="beam" or
            summary["manifest_sha256"]!=reg["manifests"][summary["dataset"]]["sha256"] or
            summary["generator_rev"]!=Path(reg["model"]).name or
            summary["verifier_rev"]!=Path(reg["verifier"]).name or
            summary["measurement_epoch"]<reg["epoch"] or
            not 0<len(rows)<=planned["n"] or (reg["mode"]!="profile" and len(rows)!=planned["n"])):
        raise ValueError("The measured arm does not match its registered model, workload or GPU assignment.")
    outcomes = serving(rows,raw["zero"],deadline)
    if not raw.get("sampler_priming"):
        raise ValueError("The common sampler warm-up receipt is missing.")
    runs = dict(summary, mode=reg["mode"], pair=reg["pair"], source_dataset=reg["dataset"],
                route=raw["settings"]["verifier_routing"], service=outcomes,
                decision_sha256=reg["decision_sha256"], requested=planned["n"],
                verified_decode_pass=sum(measure.clean_verified(r) and bool(r.get("branches")) and
                     all(measure.good_decode(b) for b in r["branches"]) for r in rows),
                profile_checkpoints=raw["profile_receipt"]["checkpoints"],
                common_prefix={str(n):dict(serving(rows[:n],raw["zero"],deadline),sha256=digest_prefix(raw,n),
                                        accuracy=sum(x["ok"] for x in summary["joined_quality"][:n])/n)
                               for n in (64,128,256,512) if len(rows)>=n},
                # The timing fields use disjoint phases of one cold scope.
                startup_s=Path(raw["settings"]["ready"]).stat().st_mtime-case["began"],
                startup_by_worker=startup_logs(path.parent/"server"),
                warm_client_s=summary["measurement_epoch"]-info["began"],
                sampler_prime_s=raw["sampler_priming"]["wall_s"],
                replay_s=outcomes["offer_span_s"], drain_s=outcomes["drain_s"],
                client_wall_s=info["ended"]-info["began"],
                scope_reserved_gpu_s=(receipt["experiment_ended_epoch"]-receipt["started_epoch"])*len(reg["gpus"]),
                profile_decision_s=sum(x["decision_overhead_s"] for x in raw["profile_receipt"]["checkpoints"]),
                failure_types=dict(Counter(str(r.get("error","UNSPECIFIED")).split(":")[0]
                                           for r in rows if r["status"]!="OK")))
    gen_tokens = [sum(len(b["token_ids"]) for b in r["branches"]) for r in rows]
    work = [measure.work(r) for r in rows]
    runs["length"] = dict(initial_input=stats([r["input_tokens"] for r in rows]),
                          selected_output=stats([r["selected_tokens"] for r in rows if
                                                 r["status"]=="OK" and "selected_tokens" in r]),
                          total_generated_recorded=stats(gen_tokens),
                          discarded_recorded=stats([r.get("discarded_tokens",0) for r in rows]),
                          verification_groups=stats([v["v_calls"] for v in work]),
                          verification_candidates=stats([v["v_candidates"] for v in work]),
                          verification_groups_submitted=stats([sum("v_submit" in v for v in r["verifications"])
                                                               for r in rows]),
                          verification_candidates_submitted=stats([sum(v.get("num_inputs",0)
                              for v in r["verifications"] if "v_submit" in v) for r in rows]),
                          verification_initial_input=stats([v["v_input"] for v in work]),
                          verification_input_with_verdict=stats([v["v_input"]+v["v_verdict_input"] for v in work]),
                          verification_critique=stats([v["v_critique"] for v in work]),
                          total_generated_recorded_tokens=sum(gen_tokens),
                          total_generated_native_tokens=native_tokens(raw))
    aligned = "128" if reg["mode"]=="profile" else str(planned["n"])
    if aligned in runs["common_prefix"] and reg["mode"] in ("profile","long"):
        prefix = summarize(rows[:int(aligned)],raw["zero"]) if len(rows)!=int(aligned) else raw["summary"]
        runs["common_prefix"][aligned].update(ttft_p95_ms=prefix["ttft_ms"]["p95"],
            tpot_p95_ms=prefix["tpot_ms"]["p95"],tbt_p99_ms=prefix["tbt_ms"]["p99"])
    # Keep native sequence counters, allocation, and coarse samples separately.
    # They are not GPU service time. Full samples remain in the external raw trace.
    runs.pop("sampled_native", None)
    return runs


def gather(root, name, workers=2):
    reg_path = root/"design"/(name+".registration.json")
    reg = load(reg_path)
    if sha(root/"design"/(name+".json")) != reg["suite_sha256"]:
        raise ValueError("The frozen suite changed.")
    lease_path = root/"leases"/(name+".json")
    lease = load(lease_path)
    if lease["gpus"]!=reg["gpus"]:
        raise ValueError("The measured GPU lease does not match the registration.")
    todo, failures, case_receipts = [], [], []
    for key in reg["layouts"]:
        case_dir = root/name/key
        case_doc = case_dir/"case.json"
        if not case_doc.is_file():
            failures.append(dict(layout=key,reason="NO_CASE_RECEIPT"))
            continue
        case = load(case_doc)
        case_receipts.append(dict(name=key,state=case["status"],began=case["began"],ended=case["ended"],
                                  source=str(case_doc),sha256=sha(case_doc),
                                  client_exit=[(x["name"],x["status"]) for x in case["clients"]]))
        if case["status"] != "COLLECTED":
            failures.append(dict(layout=key,reason=case["status"]))
        for frame in reg["cells"]:
            label = frame["key"]
            path = case_dir/(label+".json.gz")
            if not path.is_file():
                codes = [x["status"] for x in case["clients"] if x["name"]==label]
                failures.append(dict(layout=key,cell=label,reason="NO_TRACE",client_exit=codes))
                continue
            todo.append((root,path,reg,case,lease,reg["deadline"],frame))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, error in pool.map(checked,todo):
            if row:
                rows.append(row)
            if error:
                failures.append(error)
    return dict(scope="COLLECTED_NATIVE_STATIC", registration=reg,
                registration_sha256=sha(reg_path), lease_sha256=sha(lease_path), lease=lease,
                failures=failures, case_receipts=case_receipts, arms=rows)


def checked(args):
    try:
        return one(args), None
    except (ValueError, OSError, KeyError, TypeError) as e:
        root,path,*_ = args
        return None, dict(layout=path.parent.name,cell=path.name.removesuffix(".json.gz"),
                          trace=str(path.relative_to(root)),reason=type(e).__name__,detail=str(e))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    report = gather(a.root,a.name,a.workers)
    save(a.out,report)
    print(a.name,len(report["arms"]),len(report["failures"]),flush=True)


if __name__ == "__main__":
    main()
