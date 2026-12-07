"""Test a path-progress signal without using future branch decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import ceil, inf
from pathlib import Path
from statistics import mean, median

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .joint import read
from .queue_ablation import paired, project
from .risk import blocked, historical
from .signals import end_v, finished_by
from .trace_facts import DEADLINES


def at_cut(raw, count, deadline):
    """A declared fence cap is an opportunity count, not future observed work."""
    settings = raw["settings"]
    cut = raw["rows"][count]["scheduled"]
    plans = raw.get("capacity_client", {}).get("search_by_arrival")
    age=[]
    age_weighted_unreleased=unreleased=two_turn_debt=0.
    known_v_inputs=known_v_candidates=0.
    for i, r in enumerate(raw["rows"][:count]):
        if r["scheduled"]>=cut or finished_by(r,cut):
            continue
        a=min(2.,(cut-r["scheduled"])/deadline)
        age.append(a)
        policy=plans[i] if plans else settings["algorithm"]
        if policy=="cot":
            continue
        sent=[v for v in r.get("verifications",[]) if v.get("v_submit",inf)<cut]
        pending=[v for v in sent if end_v(v, r.get("observed_complete",r.get("done",inf)))>=cut]
        for v in pending:
            # Both payload and branch count are known at submit. Scores and
            # critique completion come later and are never used.
            known_v_inputs+=sum(v.get("input_tokens", []))
            known_v_candidates+=len(v.get("branches",[]))
        if policy!="beam" or settings.get("terminal_every",0):
            continue
        declared_fences=ceil(settings["rounds"]/settings["verify_every"])+1
        entered_final = any(g.get("id")=="gfinal" and g["started"]<cut
                            for g in r.get("generations",[]))
        if entered_final:
            remaining=int(not any(v.get("id")=="vfinal" for v in sent))
        else:
            remaining=max(0,declared_fences-len(sent))
        unreleased+=remaining
        age_weighted_unreleased+=a*remaining
        # Distinguish D-ready search from a user already blocked on V.
        if not pending and remaining>0:
            two_turn_debt+=a*remaining
    user=(mean(age) if age else 0.,median(age) if age else 0.,max(age,default=0.))
    known=(known_v_candidates/count,known_v_inputs/max(1,count*256))
    latent=(unreleased/count,age_weighted_unreleased/count,two_turn_debt/count)
    return dict(age=user,ready_verification=known,unreleased_fences=latent)


def crunch(job):
    path, expected, pair, n = job
    if sha(path)!=expected:
        raise ValueError(f"Raw trace changed: {path}.")
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    return path, {r:at_cut(raw,r,DEADLINES[pair]) for r in n}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","facts","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    entries=[x for x in read(a.facts) if x["meta"]["pair"] in ("m1","m3")]
    selections={}
    records={}
    for rung in (64,128):
        for target in ("instability","deadline"):
            records[rung,target]=list(historical(entries,mode="phase",rung=rung,target=target))
            for r in records[rung,target]:
                selections.setdefault(r["path"],set()).add(rung)
    identities={r["meta"]["path"]:r["meta"] for r in entries}
    scopes=[(a.root/path,identities[path]["sha256"],identities[path]["pair"],sorted(rungs))
            for path,rungs in sorted(selections.items())]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        features={str(path.relative_to(a.root)):rs for path,rs in pool.map(crunch,scopes)}
    result={}
    for (rung,target), trials in records.items():
        groups={}
        for variant in ("generic_age","phase_age","phase_age_known","phase_age_known_latent"):
            expanded=[]
            for r in trials:
                row=features[r["path"]][rung]
                base=project(r["x"],"generic" if variant=="generic_age" else "generic_dv")
                x=base+list(row["age"])
                if "_known" in variant:
                    x+=list(row["ready_verification"])
                if "_latent" in variant:
                    x+=list(row["unreleased_fences"])
                expanded.append(dict(r,x=x))
            groups[variant]=blocked(expanded)
        control=groups["phase_age_known"]
        result[f"{rung}_{target}"]=dict(
            summaries={k:r["summary"] for k,r in groups.items()},
            latent_delta_brier=paired(groups["phase_age_known_latent"],control))
    save(a.out,dict(scope="HISTORICAL_DEVELOPMENT_NO_FUTURE_POSITIONS",
                    source_facts_sha256=sha(a.facts),raw_arms=len(scopes),results=result,
                    caveat="Structural fence opportunity counts depend only on declared rounds, observed submits "
                    "and observed final-stage entry. They are not a claim about future branch survival, "
                    "kernel demand, measured goodput or a prospective stopping rule."))


if __name__=="__main__":
    main()
