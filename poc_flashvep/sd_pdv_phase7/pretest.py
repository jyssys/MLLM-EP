"""Collect development gates and fit once before the first held-out launch."""

import argparse
from pathlib import Path
from time import monotonic, sleep

from .candidate_registry import registry
from .common import digest, read, write
from .correctness import compare_runs
from .deployment_optimizer import fit, freeze
from .history_dataset import export_history
from .service_demand_model import load_kv,load_physical


# Each pair uses the same seed, bank, repeat size, and output policy.
GATE_PAIRS={
    "b_gate2_ar": ("b_gate2_dflash",),
    "b_gate3_ar": ("b_gate3_dflash","b_gate3_eagle","b_gate3_dflash7","b_gate3_eagle3","b_gate3_eagle7"),
    "b_gate4_ar": ("b_gate4_dflash","b_gate4_eagle"),
    "b_gate4_long_ar": ("b_gate4_long_dflash",),
    "b_gate5_ar": ("b_gate5_dflash",),
}


def external_gate(cases,checks):
    grouped={}
    for r in checks:
        if (r.get("status")!="GREEDY_FULL_OUTPUT" or not r.get("candidate")
                or r.get("layout") not in {"pv_shared_ref","2pv_1d","3pv_1d","4pv_1d"}):
            continue
        path=Path(r["candidate"]).parent/"plan.json"
        if not path.is_file():
            continue
        p=read(path)
        physical={int(w["gpu"]) for w in p["servers"]}
        physical.update(int(w["draft_physical_gpu"]) for w in p["servers"] if "draft_physical_gpu" in w)
        key=(p["method"],p["k"],len(physical),p["layout"])
        grouped.setdefault(key,[]).append(r)
    for c in cases:
        if not c.get("pv_layout"):
            continue
        key=(c["method"],c["k"],c["budget"],c["pv_layout"])
        support=grouped.get(key,())
        valid=bool(support and all(x["passed"] for x in support))
        c["external_gate"]=dict(status="QUALIFIED" if valid else "HOLD_RUNTIME_CORRECTNESS",
                               evidence=[r["candidate"] for r in support])
        if not valid:
            c["pv_layout"]=None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","split","test","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--archive",type=Path,action="append",required=True)
    p.add_argument("--native-gate",type=Path,action="append",required=True)
    p.add_argument("--physical",type=Path,action="append",required=True)
    p.add_argument("--kv",type=Path,action="append",default=[])
    a=p.parse_args()
    if next((a.raw/"runs").glob("b_eval_*"),None):
        raise RuntimeError("Held-out execution already exists. Do not refit.")
    scopes=[
        "b_native4_development_controls","b_native4_correctness_and_history_c_r2",
        "b_native4_context_training","b_native5_history_c","b_history_a_low_load_probes",
        "b_native3_correctness_and_history_c","b_native3_k_correctness","b_native2_tp_gate_and_online_history",
    ]
    missing=[s for s in scopes if not (a.raw/"leases"/(s+".json")).is_file()]
    if missing:
        p.error("Calibration scope has not closed: "+", ".join(missing))
    extra=["b_history_c_offset_validation"]
    primary5=read(a.raw/"leases"/"b_native5_history_c.json")
    if primary5["started_epoch"] is None:
        extra.append("b_native5_history_c_r2")
    for name in extra:
        close=a.raw/"leases"/(name+".json")
        waiting=monotonic()
        while not close.is_file():
            if monotonic()-waiting>5400:
                p.error("The registered scope did not close: "+name)
            sleep(12)
    runs=a.raw/"runs"
    gates=[x for ref,paths in GATE_PAIRS.items() for x in compare_runs(runs/ref,[runs/c for c in paths])]
    gpath=a.out/"same_tp_correctness.json"
    write(gpath,gates)
    cand=registry([gpath,*a.native_gate])
    write(a.out/"candidate_registry.json",cand)
    print("Phase VII Greedy cohorts",sum(x["passed"] for x in gates),"/",len(gates),flush=True)
    export_history(a.archive,False,a.raw,read(a.split),a.out/"history",registry=cand)
    corpus={label:read(a.out/"history"/f"history_{label}.json") for label in "ABC"}
    physical=load_physical(a.physical)
    if len(physical)<5:
        raise RuntimeError("Too few qualified physical priors.")
    kv=load_kv(a.kv)
    model,bands=fit(corpus,physical,a.out,kv=kv)
    write(a.out/"physical_training_anchors.json",physical)
    write(a.out/"kv_training_anchors.json",kv)
    params=dict(history=digest(a.out/"history"/"history_receipt.json"),
                history_digests={k:digest(a.out/"history"/f"history_{k}.json") for k in corpus},
                registry=digest(a.out/"candidate_registry.json"),
                parameters=digest(a.out/"model_parameters.json"),
                physical_digest=digest(a.out/"physical_training_anchors.json"),
                kv_digest=digest(a.out/"kv_training_anchors.json"),
                source_hashes={f.name:digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
                training_cohorts={k:len(v) for k,v in corpus.items()})
    test=read(a.test)
    external_gate(test["cases"],gates+[r for p in a.native_gate for r in read(p)])
    write(a.out/"resolved_test_manifest.json",test)
    cases=freeze(sum(corpus.values(),[]),cand,test,a.out,model,bands,params)
    for case in cases:
        print(case["case"],len(case["candidate_layouts"]),
              {k:case["predictions"][k]["best_effort"] for k in ("M0","M1","M2")},flush=True)


if __name__=="__main__":
    main()
