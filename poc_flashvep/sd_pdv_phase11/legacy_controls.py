"""Replay Phase X homogeneous decisions on matched Phase XI development cells."""

import argparse
import ast
from collections import defaultdict
import csv
from pathlib import Path
import re

from ..sd_pdv_phase7.candidate_registry import native_layout
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.history_dataset import arrival_features, input_row, summarize_inputs
from ..sd_pdv_phase10.optimizer import JointPredictor
from .evaluation import primary


POLICIES={"H0":"C0","H1":"C1","H2":"C3","H3":"C6","H4":"C7","H5":"C8"}


def run(serving,history,anchors,out):
    donors=[history/f"history_{s}.json" for s in "ABC"]
    source=[anchors/"physical_training_anchors.json",anchors/"kv_training_anchors.json"]
    learner=JointPredictor([d for f in donors for d in read(f)],*(read(f) for f in source))
    with (serving/"development_online.csv").open(encoding="utf-8") as fp:
        rows=list(csv.DictReader(fp))
    cells=defaultdict(list)
    for r in rows:
        if (r.get("evidence")=="DEVELOPMENT_SCREEN" and r["budget"] in {"3","4","5"}
                and r["method"] in {"dflash","eagle3"} and r["policy"]=="rr"
                and r["heterogeneous"]=="False" and re.fullmatch(r"\d+p_\d+dv",r["layout"])
                and set(ast.literal_eval(r["workers_k"]))=={int(r["producer_k"])}):
            key=tuple(r[k] for k in ("method","budget","workload","qps","gpus","offered",
                                    "prompt_order_sha256","arrival","arrival_seed"))
            cells[key].append(r)
    output=[]
    cells_used=[]
    for (method,budget,workload,qps,*_), group in sorted(cells.items()):
        f=read(Path(group[0]["path"]))
        slots=[row["scheduled"]-f["rows"][0]["scheduled"] for row in f["rows"]]
        inputs=[input_row(r) for r in f["rows"]]
        features=(summarize_inputs(inputs,len(inputs),float(qps),f["arrival"],slots[-1])|
                  arrival_features(slots))
        measured=defaultdict(list)
        for r in group:
            measured[int(r["producer_k"]),r["layout"]].append(r)
        candidates=[(k,native_layout(layout,int(budget))) for k,layout in sorted(measured)]
        slo=primary(workload)
        choices=learner.predict(method,candidates,features,inputs,slo,include_ablation=False)
        for h,c in POLICIES.items():
            decision=choices[c]
            picked=decision.get("best_effort")
            obs=measured.get((picked["k"],picked["layout"]),[]) if picked else []
            ranks=[dict(run=r["run"],goodput=float(r["goodput"]),attaining=int(r["attaining"]),
                        offered=int(r["offered"]),stable=r["stable"]=="True",
                        feasible=r["primary_feasible"]=="True") for r in obs]
            output.append(dict(policy=h,phase_x_policy=c,method=method,budget=int(budget),
                workload=workload,qps=float(qps),input_order_sha256=group[0]["prompt_order_sha256"],
                arrival=group[0]["arrival"],arrival_seed=group[0]["arrival_seed"],
                registered_homogeneous_candidates=len(candidates),
                screening_records=len(group),predicted_feasibility_state=decision["status"],
                layout=picked["layout"] if picked else None,k=picked["k"] if picked else None,
                predicted_attainment=float(picked["predicted_attainment"]) if picked else None,
                predicted_goodput=float(picked["predicted_goodput"]) if picked else None,
                predicted_tpot_p95_ms=float(picked["tpot_p95_ms"]) if picked else None,
                measured_development_receipts=ranks,
                evidence="OFFLINE_LEGACY_POLICY_REPLAY",
                scope="Historical model and observed development candidates only. No new held-out run."))
        cells_used.append(dict(method=method,budget=int(budget),workload=workload,qps=float(qps),
                               candidates=len(candidates),attempts=len(group)))
    out.mkdir()
    csv_write(out/"legacy_homogeneous_controls.csv",output or [{"evidence":"UNMEASURED"}])
    write(out/"legacy_control_receipt.json",dict(
        tested_cells=cells_used,model=learner.parameters(),source_sha256={str(f):digest(f) for f in donors+source},
        no_heldout=True,feature_scope="Input length, allowed cap, class and scheduled arrivals only."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("serving","history","anchors","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.serving,a.history,a.anchors,a.out)


if __name__=="__main__":
    main()
