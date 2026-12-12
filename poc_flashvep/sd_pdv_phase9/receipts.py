"""Register correctness gates, observer triplets, and matched comparisons."""

import argparse
from pathlib import Path

from ..sd_pdv_phase7.common import read, write
from .evaluation import correctness


def run(name, layout, workload="w6"):
    return f"runs/{name}/{layout}/00_{workload}_0.json"


def gates(raw, out):
    registered = []
    qualified = set()
    natural = run("gate_natural_ar","agg")
    fixed = run("gate_ar_exact","agg","i1k_o1024")

    def add(reference, candidate, mode, layout, method, cancel=False, scope=""):
        row=dict(reference=reference,candidate=candidate,method=method,
                 layout=layout,policy=mode,gate_scope=scope)
        if cancel:
            row["cancel"]=True
        if not cancel and (raw/reference).is_file() and (raw/candidate).is_file():
            result=correctness(raw/reference,raw/candidate)
            if result["qualified"]:
                if scope=="Exact DFlash Natural EOS; TP1 workers":
                    qualified.add(("2p_1dv" if layout=="pd" else layout,mode))
        registered.append(row)

    for method,alias in (("dflash","dflash"),("eagle3","eagle")):
        for layout in ("agg","pd"):
            add(fixed,run("gate_sass_"+alias,layout,"i1k_o1024"),"sass",layout,method,
                scope="Exact long controlled generation")
            add(natural,run("gate_natural_"+alias,layout),"sass",layout,method,
                scope=f"Exact {'DFlash' if method=='dflash' else 'EAGLE3'} Natural EOS; TP1 workers")
    add(natural,run("gate_natural_dflash","pv_shared_ref"),"sass","pv_shared_ref","dflash",
        scope="Exact DFlash Natural EOS; TP1 workers")
    for mode,layouts in (("load",("agg","pd")),("deadline",("agg","pd")),
                          ("aggregate",("agg","pd","pv_shared_ref")),
                          ("prefill",("agg","pd","pv_shared_ref"))):
        for layout in layouts:
            suffix="native" if mode=="prefill" and layout!="pv_shared_ref" else "natural"
            name="gate_dflash_load_pd" if mode=="load" and layout=="pd" else "gate_dflash_"+mode+"_"+suffix
            add(natural,run(name,layout),mode,layout,"dflash",
                scope="Exact DFlash Natural EOS; TP1 workers")
    for mode in ("deadline","aggregate","prefill"):
        add(natural,run("gate_eagle_"+mode+"_natural","agg"),mode,"agg","eagle3",
            scope="Exact EAGLE3 Natural EOS; TP1 workers")
    for mode in ("deadline","aggregate","sass","prefill"):
        add(natural,run("gate_graph_"+mode+"_natural","2pv_1d"),mode,"2pv_1d","dflash",
            scope="Exact DFlash Natural EOS; 3GPU Shared Drafter")
    for mode,layouts in (("aggregate",("agg",)),("sass",("agg","2p_2dv"))):
        for layout in layouts:
            add(natural,run("gate_four_"+mode,layout),mode,layout,"dflash",
                scope="Exact DFlash Natural EOS; 4GPU TP1 workers")
    for layout in ("agg","pd","pv_shared_ref"):
        add(fixed,run("gate_cancel_dflash",layout,"i1k_o1024"),"sass",layout,"dflash",True,
            scope="Cancellation, concurrent siblings, and same-prompt refill")
    write(out/"correctness_plan.json",registered)
    write(out/"qualified_current.json",sorted(qualified))
    print("Current DFlash qualifications:",sorted(qualified),flush=True)

    profiles = [("ordinary", "obs_pv_physical_", "2pv_1d"),
                ("batch_invariant", "obs_pv_bi_", "2pv_1d")]
    write(out/"observer_plan.json",[dict(profile=name,
        **{field:run(prefix+variant,layout) for field,variant in
           (("before","before"),("observed","sampled"),("after","after"))})
        for name,prefix,layout in profiles])


def comparisons(raw, out, agenda, links):
    arms = {r["name"]:r for r in agenda}
    specs=[]

    def endpoint(name):
        arm=arms[name]
        return run(name,arm["layouts"],arm["workloads"].split(":")[0])

    def compare(name,left,right,ablation=False):
        if left in arms and right in arms and left!=right:
            if arms[left]["gpus"]!=arms[right]["gpus"]:
                raise ValueError("Do not pair different physical GPU sets.")
            specs.append(dict(name=name,left=endpoint(left),right=endpoint(right),ablation=ablation))

    native,graph = links.get("deployments",{}),links.get("graph",{})
    for layout in ("agg","pd"):
        ours=native.get(layout+"_sass")
        for mode in ("s1","s2","load","deadline","aggregate"):
            compare(f"{layout}/S6 vs {mode}",native.get(layout+"_"+mode),ours)
    for base in ("d4_m1","d3_worker","scheduler_only","generic","best_static"):
        compare(f"D6 joint vs {base}",native.get(base),native.get("joint"))
    for base in ("pv8192","pv4096","prefill","deadline","aggregate"):
        compare(f"Graph/S6 vs {base}",graph.get(base),graph.get("sass_matched"))
    compare("Graph same global: static prefill cap",graph.get("pv8192"),graph.get("prefill"))
    compare("Native P/DV vs Agg on the Graph experiment GPU set",graph.get("agg"),graph.get("pd"))
    compare("Graph static PV/D vs Native P/DV",graph.get("pd"),graph.get("pv4096"))
    compare("Graph tuned SASS vs Native P/DV",graph.get("pd"),graph.get("sass"))
    compare("Graph independent sustained repeat: SASS vs S5",
            "test_graph_repeat_aggregate","test_graph_repeat_sass_matched")
    for mode in ("aggregate","no_progress","no_acceptance","no_adaptive","no_priority","global"):
        compare("SASS ablation vs "+mode,"test_ablation_"+mode,"test_ablation_sass",True)
    for work in ("medium_dflash","medium_eagle3","mixed_dflash"):
        for mode in ("static","native","prefill","deadline","aggregate"):
            key=f"test_{work}_{mode}"
            if key in arms:
                compare(f"{work}/SASS vs {mode}",key,f"test_{work}_sass")
    for i in (1,2,3):
        prefix=f"test_confirm_native_{i}_"
        for mode in ("static","aggregate"):
            compare(f"Agg independent start {i}/S6 vs {mode}",prefix+mode,prefix+"sass")
    compare("Bursty sustained/S5 vs static","test_mixed_sustained_static","test_mixed_sustained_s5")
    compare("Bursty sustained/S6 vs static","test_mixed_sustained_static","test_mixed_sustained_s6")
    compare("Bursty sustained/S6 vs S5","test_mixed_sustained_s5","test_mixed_sustained_s6")
    compare("Four GPUs/Agg S6 vs S5","test_four_dp4_s5","test_four_dp4_s6")
    compare("Four GPUs/Agg S6 vs Native TP2×DP2","test_four_tp_dp","test_four_dp4_s6")
    compare("Four GPUs/2P/2DV S6 vs Native","test_four_2p2dv","test_four_2p2dv_s6")
    write(out/"comparison_plan.json",specs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--agenda-dir",type=Path,action="append",default=[])
    a=p.parse_args()
    gates(a.raw,a.out)
    if a.agenda_dir:
        arms, scope = [], {}
        for directory in a.agenda_dir:
            arms.extend(read(directory/"agenda.json"))
            for key,value in read(directory/"scopes.json").items():
                scope.setdefault(key,{}).update(value)
        comparisons(a.raw,a.out,arms,scope)


if __name__=="__main__":
    main()
