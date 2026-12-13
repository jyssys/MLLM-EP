"""Freeze the held-out inputs, predictions, and real serving commands."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter,time

from ..sd_pdv_phase7.common import digest, origin, read, stable_rank, write
from ..sd_pdv_phase7.history_dataset import arrival_features, input_row, summarize_inputs
from ..sd_pdv_phase7.latency_predictor import SLO
from ..sd_pdv_phase7.test_contracts import scheduled
from .correctness import gates
from .optimizer import JointPredictor, candidate_space, decision_key
from .serve import source_manifest


MODULE = __package__ + ".serve"


def case_inputs(manifest, c, forbidden):
    source = manifest["banks"][c["workload"]]
    bank=Path(source["bank"])
    if digest(bank)!=source["sha256"]:
        raise ValueError("Frozen held-out bank hash differs.")
    prompts = read(bank)["rows"][:c["warm"]+c["n"]]
    if len(prompts)!=c["warm"]+c["n"] or source["warm"]!=c["warm"]:
        raise ValueError("Held-out prompt count or warm-up differs from the bank receipt.")
    for r in prompts:
        if origin(r) in forbidden[0] or r["prompt_sha256"] in forbidden[1]:
            raise ValueError("A held-out source or prompt occurs in fitting history.")
    requests=[input_row(r,True) for r in prompts[c["warm"]:]]
    arr=scheduled(c["n"],c["qps"],c["arrival"],c["seed"])
    features=summarize_inputs(requests,c["n"],c["qps"],c["arrival"],arr[-1])|arrival_features(arr)
    return dict(bank=str(bank),bank_sha256=source["sha256"],features=features,inputs=requests,
                arrival_schedule=arr,
                evaluation_documents=len({origin(r) for r in prompts[c["warm"]:]}),
                prompt_hashes=[r["prompt_sha256"] for r in prompts[c["warm"]:]])


def argv(raw,c,k,layout,label,port,extra=(),offset=0):
    g=','.join(map(str,c["gpus"]))
    out=raw/"runs"/label
    return ["--gpus",g,"--out",str(out),"--method",c["method"],"--k",str(k),
            "--layouts",layout,"--workloads",f"{c['workload']}:{c['qps']}",
            "--pools",str(Path(c["bank"]).parent),"--split","confirm","--port",str(port),
            "--n",str(c["n"]),"--warm",str(c["warm"]),"--cap","0","--seed",str(c["seed"]),
            "--cache",str(raw/f"cache_{c['method']}"),"--arrival",c["arrival"],"--timeout","780",
            "--context",str(c.get("context",18432)),"--batch","8192","--observer","off",
            "--monitor-memory",*extra]


def arm_command(lock_path, row):
    return dict(name=row["name"],module=MODULE,
                args=row["argv"][4:]+["--x-lock",str(lock_path),"--x-digest",digest(lock_path)],
                env={"SD6_DMA_MARKS":"0"},min_remaining_s=960 if row["n"]>=1000 else 600)


def predict_models(history, physical, kv, blend, equal_history=True):
    main=JointPredictor(history["A"]+history["B"]+history["C"],physical,kv,blend)
    ablation={}
    size=min(map(len,history.values()))
    for label, v in history.items():
        if len(v)>=8:
            ablation[f"history_{label}_all"]=JointPredictor(v,physical,kv,blend,controls=False)
        if equal_history and size>=8:
            retained=sorted(v,key=lambda r:stable_rank(77181,r["path"]))[:size]
            ablation[f"history_{label}_matched_budget"]=JointPredictor(retained,physical,kv,blend,
                                                                       controls=False)
    return main,ablation,size


def freeze(raw,cases,manifest,model,ablation,registry,forbidden):
    pred={}
    arms={}
    p0=26500
    for c0 in cases:
        c=c0|case_inputs(manifest,c0,forbidden)
        name=c["case"]
        slo=SLO(**c["slo"])
        allowed=candidate_space(c["method"],len(c["gpus"]),registry,c["features"]["context_max"],
                                c.get("context",18432))
        if not allowed:
            pred[name]=dict(case=c, status="NO_CORRECTNESS_QUALIFIED_CANDIDATE",
                            decisions={}, candidate_count=0)
            continue
        start=perf_counter()
        answers=model.predict(c["method"],allowed,c["features"],c["inputs"],slo)
        for label,m in ablation.items():
            answers[label]=m.predict(c["method"],allowed,c["features"],c["inputs"],slo,
                                      include_ablation=False)["C8"]
        decisions={(k,l.name):[] for k,l in allowed} if c.get("oracle_all",True) else {}
        for version,r in answers.items():
            k=decision_key(r)
            if k is not None:
                decisions.setdefault(k,[]).append(version)
        pred[name]=dict(case=c,status="FROZEN_PREDICTIONS",decisions=answers,
                        candidate_count=len(allowed),predict_seconds=perf_counter()-start)
        for i in range(c.get("repeats",1)):
            ordered=sorted(decisions)
            offset=i%len(ordered)
            for k,layout in ordered[offset:]+ordered[:offset]:
                label=f"test_{name}_r{i+1}_k{k}_{layout}"
                args=argv(raw,c,k,layout,label,p0)
                p0=26500+(p0+37-26500)%6000
                arms[label]=dict(name=label,case=name,method=c["method"],k=k,layout=layout,argv=args,
                                 budget=len(c["gpus"]),gpus=c["gpus"],qps=c["qps"],n=c["n"],
                                 warm=c["warm"],bank=c["bank"],bank_sha256=c["bank_sha256"],
                                 workload=c["workload"], repeat=i+1, decisions=decisions[k,layout],
                                 selection_scope="CANDIDATE_ORACLE" if not decisions[k,layout] else "POLICY_SELECTION")
    return pred, arms


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","cases","inputs","history","previous","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--correctness",type=Path,action="append",default=[])
    p.add_argument("--no-history-ablation",action="store_true")
    a=p.parse_args()
    history={k:read(a.history/f"history_{k}.json") for k in "ABC"}
    bank=read(a.inputs)
    prior_dir=a.previous
    r=read(a.history/"history_receipt.json")
    forbidden=set(r["source_ids"]),set(r["prompt_sha256"])
    gate=gates(read(prior_dir/"candidate_registry.json"),[
        x for path in a.correctness for x in read(path) if all(
            k in x for k in ("method","k","budget","layout"))])
    previous=read(prior_dir/"model_parameters.json")
    models, variants, size=predict_models(history,read(prior_dir/"physical_training_anchors.json"),
        read(prior_dir/"kv_training_anchors.json"),previous["M1"]["blend"],not a.no_history_ablation)
    predictions, arms=freeze(a.raw,read(a.cases),bank,models,variants,gate,forbidden)
    if not arms:
        raise RuntimeError("No held-out arm satisfies a correctness and memory gate.")
    a.out.mkdir()
    model_parameters=a.out/"model_parameters.json"
    write(model_parameters,dict(main=models.parameters(),
         history={s:x.parameters() for s,x in variants.items()},same_budget_cohorts=size,
         history_counts={s:len(x) for s,x in history.items()}))
    predictions_file=a.out/"predictions.json"
    write(predictions_file,predictions,compact=True)
    hold=a.out/"selection_lock.json"
    write(hold, dict(sealed_epoch=time(),source_sha256=source_manifest(),arms=arms,
        fit_source_sha256={name:digest(Path(__file__).parent/name)
                           for name in ("study.py","optimizer.py","records.py","correctness.py","inputs.py")},
        case_manifest_sha256=digest(a.cases),predictions_sha256=digest(predictions_file),
        model_parameters_sha256=digest(model_parameters),
        history_sha256={s:digest(a.history/f"history_{s}.json") for s in "ABC"},
        history_receipt_sha256=digest(a.history/"history_receipt.json"),
        inputs_sha256=digest(a.inputs),
        correctness_sha256={str(r):digest(r) for r in a.correctness},
        prior_registry_sha256=digest(prior_dir/"candidate_registry.json"),
        defaults=dict(token_budget=8192,primary_architecture="Native P/DV TP1",
                      near_tie_relative=.05,ttft_e2e_throughput_guard=.05,
                      objective="Minimize TPOT within 5% of the best feasible goodput, then minimize TTFT.")))
    print("Sealed",len(predictions),"cases and",len(arms),"online arms:",digest(hold),flush=True)


if __name__=="__main__":
    main()
