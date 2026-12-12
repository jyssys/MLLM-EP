"""Construct Phase IX's clean test agenda from frozen inputs and development."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..sd_pdv_phase7.common import digest, read, write
from .deployment import config_record, summarize_configs, tune_static
from .evaluation import analyze
from .policy import Config


GRAPH = ("--shared-policy", "bounded", "--shared-merge-us", "250",
         "--shared-transport", "mapped_host", "--shared-control", "packed",
         "--shared-single-view", "--shared-telemetry", "--shared-draft-graph",
         "FULL_DECODE_ONLY")
LAYOUT = {"agg": "Agg", "2p_1dv": "2P/1DV", "1p_2dv": "1P/2DV",
          "pd_dv_tp2": "P TP1 / DV TP2", "2pv_1d": "Graph 2PV/1D", "2p_2dv": "2P/2DV",
          "agg_tp2": "Agg TP2×DP"}
POLICY = {"native": "S0", "prefill": "S2", "load": "S3", "deadline": "S4",
          "aggregate": "S5", "sass": "S6"}


def variant(layout, mode, tokens=8192, **config):
    return dict(layout=layout, policy=mode, batch_tokens=tokens,
                policy_config=asdict(Config(mode=mode, **config)))


def canonical(record):
    cfg = record.get("policy_config") or dict(mode=record["policy"])
    if cfg["mode"]=="native":
        cfg = {"mode":"native"}
    return record["layout"], record["batch_tokens"], asdict(Config(**cfg))


def best_development(table, layout, modes):
    candidates = {k:v for k,v in table.items() if k[0]==layout and k[1] in modes}
    if not candidates:
        raise ValueError(f"Missing development controls for {layout}, {modes}.")
    winner = min(candidates, key=lambda x: (candidates[x]["attainment"]<.90,
                 -candidates[x]["slo_goodput"], candidates[x]["ttft_ms_p95"], x))
    return config_record(winner,table)


class Agenda:
    def __init__(self, raw, results):
        if any(r["holdout"] for r in results):
            raise ValueError("The registered test agenda must precede all test outcomes.")
        self.raw, self.results = raw, results
        self.items, self.scopes = [], defaultdict(list)
        self.port = 47700

    def add(self, scope, scenario, key, gpus, method, k, contract, record, tag=None):
        layout, tokens, cfg = canonical(record)
        native = ["--port",str(self.port),"--cap","0","--cache",
                  str(self.raw/("cache_"+method)),"--timeout","450",
                  "--monitor-memory","--observer","off"]
        self.port += 12
        if self.port>65000:
            raise ValueError("Test port allocation exceeds capacity.")
        if layout=="2pv_1d":
            native.extend(GRAPH)
        name = "test_" + key
        self.items.append(dict(name=name, scenario=scenario, gpus=gpus, method=method, k=k,
                               **contract, layouts=layout, static_global=tokens, policy_config=cfg,
                               native_options=native, tag=tag or label(record)))
        self.scopes[scope].append(name)
        return name

    def developmental(self, budget, names, method, k, qps, workload):
        return summarize_configs([r for r in self.results if r["dev"] and not r["correctness_only"]
            and not r["batch_invariant"] and not r["cuda_sample"] and r["budget"]==budget
            and r["method"]==method and r["k"]==k and r["workload"]==workload and r["qps"]==qps
            and r["source"].split("/")[1].startswith(names)])


def label(record):
    layout,tokens,cfg=canonical(record)
    mode=cfg["mode"]
    policy=POLICY.get(mode,mode)
    if mode=="native":
        policy=f"S0 global {tokens}"
    elif mode=="prefill":
        policy=f"S2 prefill {cfg['prefill']}"
    elif mode in {"deadline","aggregate","sass"} and cfg["prefill"]!=8192:
        policy += f" prefill {cfg['prefill']}"
    return LAYOUT.get(layout,layout)+" "+policy


def inputs(bank, qps, n, seed, warm=12, arrival="poisson", work="w6"):
    bank = Path(bank)
    return dict(workloads=f"{work}:{qps}", arrival=arrival, split="confirm", seed=seed,
                n=n,warm=warm, bank=str(bank),bank_sha256=digest(bank))


def selected_runs(agenda, selection, contract):
    case, names = "longbench_g3_q64", {}
    def add(record, alias):
        config = canonical(record)
        match = next((n for c,n in names.values() if c==config),None)
        name=match or agenda.add("longbench_native",case,"lb_"+alias,"0,1,2","dflash",15,contract,record)
        names[alias]=config,name

    add(selection["fixed_m1"],"d4_m1")
    add(selection["worker_only"],"d3_worker")
    add(selection["baseline_static"],"best_static")
    for policy in ("generic","generic_joint","joint","scheduler_only","sass_only"):
        chosen = selection[policy]
        decision = chosen["selected"] or chosen["best_effort"]
        if decision:
            add(decision,policy)
    # Preserve same-layout contrasts even if a deployment optimizer did not
    # select the layout or a policy. Share only identical executions.
    table=agenda.developmental(3,("dev_natural_","dev_longbench_native_"),"dflash",15,6.4,"w6")
    for layout,short in (("agg","agg"),("2p_1dv","pd")):
        add(variant(layout,"native"),short+"_native")
        add(best_development(table,layout,{"native"}),short+"_s1")
        if any(k[0]==layout and k[1]=="prefill" for k in table):
            add(best_development(table,layout,{"prefill"}),short+"_s2")
        for mode in ("load","deadline","aggregate","sass"):
            add(best_development(table,layout,{mode}),short+"_"+mode)
    add(variant("pd_dv_tp2","native"),"pd_tp2_static")
    return {k:n for k,(_,n) in names.items()}


def graph_runs(agenda, contract):
    case, gpu, layout = "longbench_g3_q64", "3,4,5", "2pv_1d"
    table = graph_development(agenda)
    picked = {m:best_development(table,layout,{m}) for m in ("prefill","deadline","aggregate","sass")}
    # This is a fixed-envelope contrast. The best S5 and best S6 in
    # development may use different prefill caps; keep this contrast too.
    same = picked["aggregate"]
    match = canonical(same)[2] | {"mode":"sass"}
    picked["sass_matched"] = variant(layout,"sass",
          **{k:v for k,v in match.items() if k!="mode"})
    controls = {"agg":variant("agg","native"),"pd":variant("2p_1dv","native"),
                "pv8192":variant(layout,"native"),"pv4096":variant(layout,"native",4096)}
    names, unique = {}, []
    for key,record in (controls | picked).items():
        config = canonical(record)
        name = next((a for c,a in unique if c==config),None)
        if not name:
            name=agenda.add("longbench_graph",case,"graph_"+key,gpu,"dflash",15,contract,record)
        names[key]=name
        unique.append((config,name))
    for key,record in (("prefill",picked["prefill"]),("aggregate",picked["aggregate"]),
                       ("sass_matched",picked["sass_matched"])):
        agenda.add("graph_sustained_repeat",case,"graph_repeat_"+key,gpu,"dflash",15,contract,record)
    return names


def graph_development(agenda):
    return agenda.developmental(3,("dev_pv_prefill_", "dev_pv_deadline_", "dev_pv_aggregate_",
                                  "dev_pv_sass_", "dev_pv_tuned_"),"dflash",15,6.4,"w6")


def two_gpu(agenda, controlled_bank, mixed_bank, sustained_mixed=None):
    matrix = []
    medium=inputs(controlled_bank,1.6,128,201580,work="i8k_o512")
    for method,k in (("dflash",15),("eagle3",5)):
        table = agenda.developmental(2,("dev_medium_",),method,k,1.6,"i8k_o512")
        base=tune_static(table)
        arms={"static":config_record(base,table)}
        for m in ("deadline","aggregate","sass"):
            arms[m]=best_development(table,"agg",{m})
        matrix.append(("medium_"+method,method,k,medium,arms))
    mixed=inputs(mixed_bank,3.0,128,654962,arrival="bursty")
    mix=agenda.developmental(2,("dev_mixed_",),"dflash",15,3.0,"w6")
    mixes={"native":variant("agg","native"),
           "static":best_development(mix,"agg",{"native"}),
           **{m:best_development(mix,"agg",{m}) for m in ("prefill","deadline","aggregate","sass")}}
    if canonical(mixes["static"])==canonical(mixes["native"]):
        del mixes["static"]
    matrix.append(("mixed_dflash","dflash",15,mixed,mixes))
    for work,method,k,contract,arms in matrix:
        for mode,rec in arms.items():
            agenda.add("cross_algorithms",work,f"{work}_{mode}","6,7",method,k,contract,rec)
    if sustained_mixed:
        sustained=inputs(sustained_mixed,3.0,640,202370,arrival="bursty")
        for key,rec in (("static",config_record(tune_static(mix),mix)),
                        ("s5",mixes["aggregate"]),("s6",mixes["sass"])):
            agenda.add("mixed_sustained","mixed_g2_sustained",
                       "mixed_sustained_"+key,"6,7","dflash",15,sustained,rec)


def ablations(agenda, main):
    # Ablations use the same S6 knobs except for the designated intervention.
    table=graph_development(agenda)
    a = best_development(table,"2pv_1d",{"aggregate"})
    parameters = {k:v for k,v in canonical(a)[2].items() if k!="mode"}
    short=main | {"n":128}
    for mode in ("aggregate","sass","no_progress","no_acceptance","no_adaptive","no_priority","global"):
        agenda.add("graph_ablation","longbench_g3_ablation","ablation_"+mode,"3,4,5",
                   "dflash",15,short,variant("2pv_1d",mode,**parameters))


def four_gpu(agenda, main):
    # Replicate the strong unchanged Native shapes from Phase VII. Do not
    # promote new TP4/TP8 controls without a new exactness receipt.
    contract=main | dict(n=128,workloads="w6:8.0",seed=901327)
    for key,layout,mode in (("dp4","agg","native"),("tp_dp","agg_tp2","native"),
                            ("2p2dv","2p_2dv","native"),("dp4_s5","agg","aggregate"),
                            ("dp4_s6","agg","sass"),("2p2dv_s6","2p_2dv","sass")):
        agenda.add("four_gpu","longbench_g4_short","four_"+key,"4,5,6,7","dflash",15,
                   contract,variant(layout,mode,prior=.15))


def native_confirmation(agenda, main):
    """Three independent server starts for the primary same-layout contrast."""
    table=agenda.developmental(3,("dev_natural_","dev_longbench_native_"),"dflash",15,6.4,"w6")
    contract=main | dict(n=128)
    controls={m:best_development(table,"agg",allowed) for m,allowed in (
        ("static",{"native","prefill"}),("aggregate",{"aggregate"}),("sass",{"sass"}))}
    for repeat in range(1,4):
        # Reverse execution order on the second start to vary run order.
        order=list(controls.items())
        for name,record in reversed(order) if repeat==2 else order:
            agenda.add("native_confirmation","longbench_g3_native_confirmation",
                       f"confirm_native_{repeat}_{name}","0,1,2","dflash",15,contract,record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--stage",choices=("core","secondary","all"),default="all")
    p.add_argument("--inputs",type=Path)
    p.add_argument("--selection",type=Path)
    p.add_argument("--controlled-bank",type=Path)
    p.add_argument("--mixed-bank",type=Path)
    p.add_argument("--sustained-mixed-bank",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.stage != "secondary":
        if not (a.inputs and a.selection):
            p.error("The core stage needs the independent LongBench inputs and frozen selection.")
        lock_inputs=read(a.inputs)
        contract=inputs(lock_inputs["bank"],lock_inputs["qps"],lock_inputs["n"],
                        lock_inputs["seed"],lock_inputs["warm"],lock_inputs["arrival"])
        if contract["bank_sha256"]!=lock_inputs["bank_sha256"]:
            p.error("LongBench test bank differs from its input receipt.")
        agenda=Agenda(a.raw,analyze(a.raw)[0])
        deployments=selected_runs(agenda,read(a.selection),contract)
        graph=graph_runs(agenda,contract)
        native_confirmation(agenda,contract)
        ablations(agenda,contract)
        four_gpu(agenda,contract)
    else:
        if any(q.name.startswith(("test_medium_","test_mixed_")) for q in (a.raw/"runs").iterdir()):
            p.error("Secondary test outcomes already exist.")
        agenda=Agenda(a.raw,analyze(a.raw,prefixes=("dev_medium_","dev_mixed_"))[0])
        agenda.port=50500
        deployments,graph={},{}
    if a.stage != "core":
        if not (a.controlled_bank and a.mixed_bank):
            p.error("The secondary stage needs both predeclared held-out banks.")
        two_gpu(agenda,a.controlled_bank,a.mixed_bank,a.sustained_mixed_bank)
    write(a.out/"agenda.json",agenda.items)
    write(a.out/"scopes.json",dict(scopes=dict(agenda.scopes),deployments=deployments,graph=graph))
    print("Held-out arms registered:",len(agenda.items),flush=True)


if __name__=="__main__":
    main()
