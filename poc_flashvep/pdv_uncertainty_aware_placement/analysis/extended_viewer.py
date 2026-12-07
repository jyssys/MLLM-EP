"""Attach the separately registered Hidden Demand experiment to the evidence viewer."""

import argparse
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evidence_figures import read


def profile(root, spec, key):
    plan_path=Path(spec["profile"][key]["path"])
    plan=read(plan_path)
    if (plan["gpus"] != spec["requested_gpus"] or plan["budget_gpu_s"] != spec["cap_gpu_s"] or
            plan["candidates"] != spec["candidate_layouts"]):
        raise ValueError("The profile must use the registered matching scope.")
    scope=spec["profile"][key]["name"]
    lease=root/"leases"/(scope+".json")
    selection=root/scope/"choice.json"
    if not lease.is_file() or not selection.is_file():
        return dict(state="NOT_MEASURED", key=scope, cap_gpu_s=spec["cap_gpu_s"])
    release, picked = read(lease), read(selection)
    if release["gpus"] != spec["requested_gpus"] or release["started_epoch"] is None:
        raise ValueError("The scope did not reserve its registered devices.")
    attempts=[]
    for item in picked["attempts"]:
        r=item["result"]
        attempts.append(dict(candidate=item["key"],mode=item["mode"],rung=item["rung"],
            cost=item["charge_gpu_s"],count=r.get("count"),deadline_rate=r.get("deadline_rate"),
            p95_ms=r.get("p95_ms"),status=r["status"],reason=r.get("reason"),
            checkpoints=r.get("all_observations",[]),hard_timeout=item.get("hard_timeout",False)))
    return dict(state=release["status"],key=scope,scope="MEASURED_NATIVE_PROFILING",
        cap_gpu_s=spec["cap_gpu_s"],chosen=picked["picked"],attempts=attempts,
        reserved_gpu_s=(release["experiment_ended_epoch"]-release["started_epoch"])*len(release["gpus"]),
        scout_gpu_s=picked["scout_gpu_s"],lease_sha256=sha(lease),choice_sha256=sha(selection),
        plan_sha256=sha(plan_path))


def attach(data, root, spec, part, gate, sources):
    matches=[a for a in data["studies"] if a["tag"]=="core2a_after_motivation1"]
    if len(matches)!=1:
        raise ValueError("Include the original physical-matched Core2a study.")
    base=matches[0]
    design=base["design"]
    if ([int(x) for x in design["gpus"].split(",")] != spec["requested_gpus"] or
            spec["scope"] != "PROSPECTIVE_NATIVE_MATCHED_RISK_ABLATION"):
        raise ValueError("Hidden Demand requires a separate confirmation on the registered device set.")
    older = {k: dict(p,reused_control=True) for s in data["studies"]
             if s["tag"] in ("core2a_after_motivation1","core2a_controls","core2a_incumbent")
             for k,p in s["profiles"].items()}
    current={"hidden_"+k:profile(root,spec,k) for k in spec["profile"]}
    confirmed = part.get("cells",[])
    if confirmed and (part["scope"]!="MEASURED_NATIVE_HELD_OUT" or any(
            c["family"]!="hidden_matched_q3p05" or c["dataset"]!=spec["heldout_manifest"]
            for c in confirmed)):
        raise ValueError("Use only the independent Hidden Demand held-out cohort here.")
    prior_ids={c["experiment"] for s in data["studies"] for c in s["heldout"]}
    if prior_ids & {c["experiment"] for c in confirmed}:
        raise ValueError("The distinct Hidden confirmation must not be in the main viewer payload.")
    if gate["scope"]!="OUT_OF_FOLD_AS_OF_STOPPING_DIAGNOSTIC":
        raise ValueError("The retrospective release diagnostic must remain separately labeled.")
    timing={k:gate["stop_summaries"][k] for k in ("generic","queue","verifier","user_dv_ready",
            "user_dv_cadence","user_dv_search")}
    study=dict(base,tag="hidden_matched_confirmation",profiles={**older,**current},heldout=confirmed,
        note="Separate held-out problems. Forecast and earlier baseline profile costs are reused; "
             "they were not re-estimated from the confirmation.",
        release_audit=dict(scope=gate["scope"],arms=gate["arms"],failed=gate["actual_deadline_failures"],
                           stop_summaries=timing))
    return dict(data,studies=[*data["studies"],study],sources={**data["sources"],**sources})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","viewer","registry","gate","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--heldout",type=Path)
    a=parser.parse_args()
    if a.viewer.resolve()==a.out.resolve():
        parser.error("Choose a separate output to preserve the original viewer.")
    html=a.viewer.read_text()
    tag='<script type="application/json" id="payload">'
    start=html.index(tag)+len(tag)
    end=html.index("</script>",start)
    data=json.loads(html[start:end])
    proofs={str(p):sha(p) for p in (a.registry,a.gate,a.heldout) if p}
    result=attach(data,a.root,read(a.registry),read(a.heldout) if a.heldout else {},read(a.gate),proofs)
    payload=json.dumps(result,ensure_ascii=True,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    a.out.write_text(html[:start]+payload+html[end:])
    save(a.out.with_suffix(".sources.json"),dict(scope="SEPARATE_CONFIRMED_AND_RETROSPECTIVE_VIEWER",
         viewer_sha256=sha(a.out),base_viewer_sha256=sha(a.viewer),generator_sha256=sha(Path(__file__)),
         input_sha256=proofs))


if __name__=="__main__":
    main()
