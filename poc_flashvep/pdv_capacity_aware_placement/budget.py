"""Account for charged GPU reservation and the matched native replay budget."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .optimizer import save


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def duration(start, end):
    return max(0., end-start) if start is not None and end is not None else None


def physical_gpus(value):
    """Accept both the native suite CSV field and the TP suite array."""
    ids=tuple(map(int,value.split(",") if isinstance(value,str) else value))
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("A GPU scope must name distinct physical devices.")
    return ids


def stage(name):
    if "_confirm_" in name:
        return "CONFIRMATORY_NATIVE"
    if "_sampler_" in name:
        return "NATIVE_WARM_PROTOCOL_DIAGNOSTIC"
    if name.endswith("_replay") and "_final_" in name:
        return "PLACEMENT_SHORT_REPLAY"
    if "_final_" in name:
        return "FINAL_NATIVE_EVALUATION"
    if "_phase_" in name or "_physical_" in name or "_isolated_" in name:
        return "PHASE_PROFILE"
    if "_tune_" in name or "_cal_" in name:
        return "CALIBRATION"
    if "_dev_" in name:
        return "DEVELOPMENT"
    return "OTHER"


def collect_leases(root):
    rows=[]
    for path in sorted((root/"leases").glob("*.json")):
        rec=load(path)
        gpus=physical_gpus(rec["gpus"])
        start,end=rec.get("started_epoch"),rec.get("experiment_ended_epoch")
        elapsed=duration(start,end)
        rows.append(dict(scope=path.stem,stage=stage(path.stem),status=rec["status"],
            gpus=gpus,physical_gpu_count=len(gpus),start_epoch=start,end_epoch=end,
            wait_s=duration(rec.get("requested_epoch"),start),reservation_s=elapsed,
            reserved_gpu_hours=elapsed*len(gpus)/3600 if elapsed is not None else None,
            restore_s=duration(end,rec.get("ended_epoch")),source=str(path.relative_to(root))))
    totals=defaultdict(float)
    assigned=defaultdict(list)
    for row in rows:
        if row["reserved_gpu_hours"] is None:
            continue
        totals[row["stage"]]+=row["reserved_gpu_hours"]
        for gpu in row["gpus"]:
            assigned[gpu].append((row["start_epoch"],row["end_epoch"],row["scope"]))
    overlaps=[]
    for gpu, intervals in sorted(assigned.items()):
        for a,b in zip(sorted(intervals),sorted(intervals)[1:]):
            if a[1]>b[0]+.1:
                overlaps.append(dict(gpu=gpu,left=a[2],right=b[2],seconds=a[1]-b[0]))
    return dict(scopes=rows,by_stage=dict(totals),total_reserved_gpu_hours=sum(totals.values()),
                measured_scopes=sum(x["reserved_gpu_hours"] is not None for x in rows),
                detected_adjacent_overlaps=overlaps)


def arm_name(key):
    return key.replace("/","_").replace(":","_")


def replay_budget(root,receipt):
    cell=receipt["cell"]
    experiment=cell["name"]+"_replay"
    path=root/experiment/"progress.json"
    progress=load(path) or {}
    lease_path=root/"leases"/(experiment+".json")
    lease=load(lease_path) or {}
    assignment=physical_gpus(cell["gpus"])
    if progress and physical_gpus(progress["gpus"])!=assignment:
        raise ValueError(f"Replay progress changed GPU allocation: {path}.")
    if lease and set(physical_gpus(lease["gpus"]))!=set(assignment):
        raise ValueError(f"Replay lease changed physical GPUs: {lease_path}.")
    source_cases={x["name"]:x for x in progress.get("cases",[])}
    gpu_count=len(assignment)
    candidates={}
    for name in receipt["replay"]["requested"]:
        item=source_cases.get(arm_name(name),{})
        reserved_s=duration(item.get("began"),item.get("ended"))
        clients=[duration(c.get("began"),c.get("ended")) for c in item.get("clients",[])]
        client_s=sum(x for x in clients if x is not None) if reserved_s is not None else None
        candidates[name]=dict(status=item.get("status","UNOBSERVED"),
            qualified=receipt["replay"]["received"].get(name,{}).get("qualified",False),
            arm_reserved_s=reserved_s,client_with_warmup_s=client_s,
            reserved_gpu_hours=reserved_s*gpu_count/3600 if reserved_s is not None else None)
    charged=[]
    for k,decision in sorted(receipt["decisions"].items(),key=lambda x:int(x[0])):
        variants=dict(B6_TriInferStyle=decision["baselines"]["B6_TriInferStyle"])
        level=str(receipt["primary_level"])
        if level in decision["replayed_methods"]:
            variants["A"+level]=decision["replayed_methods"][level]
        for name,spec in variants.items():
            if spec.get("replay_kind")=="HISTORICAL_SHORT_CALIBRATION_ONLY" or not candidates:
                continue
            tried=[candidates[x] for x in spec["shortlist"] if x in candidates]
            measured=[x["reserved_gpu_hours"] for x in tried if x["reserved_gpu_hours"] is not None]
            charged.append(dict(cell=cell["name"],budget=int(k),policy=name,
                candidates_requested=len(spec["shortlist"]),attempted_arms=len(measured),
                qualified_arms=sum(x["qualified"] for x in tried),
                used_by_selector=spec["replay_used"],
                observed_arm_gpu_hours=sum(measured) if measured else None,
                missing_from_union=sorted(set(spec["shortlist"])-set(candidates)),
                choice=spec["choice"],source=str(path.relative_to(root))))
    elapsed=duration(lease.get("started_epoch"),lease.get("experiment_ended_epoch"))
    return dict(cell=cell["name"],gpus=cell["gpus"],candidates=candidates,charged=charged,
        union_status=lease.get("status"),union_reserved_gpu_hours=elapsed*gpu_count/3600
        if elapsed is not None else None,receipt=str(lease_path.relative_to(root)),
        boundary="Case duration includes server startup, warm-up, and teardown. Policy costs are the sum of its attempted arms. Union reservations are charged only once. This is not GPU-active time.")


def write_table(path,rows):
    if not rows:
        return
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def training_budget(root,leases,solver):
    """Give an observed full-scope cost and a client-time lower accounting bound."""
    data=load(solver)
    seen=set(data["initial_training_paths"]+data["development_paths"])
    used=sorted({Path(x).parts[0] for x in seen})
    profile=set()
    for path in map(Path,data["inputs"]):
        if path.is_relative_to(root):
            group=path.relative_to(root).parts[0]
            if any(row["scope"]==group for row in leases):
                profile.add(group)
    profile_exclusive=profile-set(used)
    durations={}
    short={}
    for n in used:
        progress=load(root/n/"progress.json") or {}
        for case in progress.get("cases",[]):
            for run in case.get("clients",[]):
                argv=run.get("command",[])
                if "--out" not in argv or "--count" not in argv:
                    continue
                loc=Path(argv[argv.index("--out")+1])
                if not loc.is_relative_to(root):
                    continue
                rel=str(loc.relative_to(root))
                if rel not in seen:
                    continue
                span=duration(run.get("began"),run.get("ended"))
                if span is not None:
                    durations[rel]=span*len(physical_gpus(progress["gpus"]))/3600
                    counts=[int(argv[i+1]) for i,k in enumerate(argv) if k=="--count"]
                    if counts[-1]<=128:
                        short[rel]=durations[rel]
    def charge(labels):
        return sum(v["reserved_gpu_hours"] or 0. for v in leases if v["scope"] in labels)
    return dict(receipt=str(solver),fitting_and_development_traces=len(seen),resolved_client_spans=len(durations),
        native_input_scopes=used,additional_dedicated_profile_scopes=sorted(profile_exclusive),
        matched_scope_gpu_hours=charge(set(used)|profile),
        additional_dedicated_profile_gpu_hours=charge(profile_exclusive),
        fit_inputs_client_gpu_hours=sum(durations.values()),
        short_fit_input_client_gpu_hours=sum(short.values()),short_fit_input_client_spans=len(short),
        fit_wall_s=data.get("fit_wall_s"),
        limit="Whole-scope accounting can include extra arms. Client spans include warm-up and exclude server launch and teardown. Short spans are not a separate independently timed baseline deployment.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seal",type=Path,action="append",default=[])
    p.add_argument("--solver",type=Path,action="append",default=[])
    a=p.parse_args()
    receipts=a.seal or sorted((a.root/"freeze").glob("*/frozen_receipt.json"))
    result=collect_leases(a.root)
    result["replay"]= [replay_budget(a.root,load(x)) for x in receipts]
    result["model_inputs"]= [training_budget(a.root,result["scopes"],x) for x in a.solver]
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"budget.json",result)
    write_table(a.out/"gpu_reservations.csv",result["scopes"])
    write_table(a.out/"replay_cost.csv",[x for r in result["replay"] for x in r["charged"]])
    print(f"{result['total_reserved_gpu_hours']:.3f} GPU-hours in {result['measured_scopes']} completed scope receipts.")


if __name__=="__main__":
    main()
