"""Check exact Target AR parity and exercise every P-to-DV route."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase10.correctness import evaluate as evaluate_same_tp


def cmp(reference, variant, cancel=False):
    r, y = read(reference), read(variant)
    plan = read(variant.parent/"plan.json")
    if (not y.get("summary") or not r.get("summary")
            or not (r.get("correctness_only") and y.get("correctness_only"))):
        return dict(qualified=False,status="HOLD_INCOMPLETE_CORRECTNESS",
                    source=str(variant),reference=str(reference))
    candidates={s["url"]:s for s in plan["servers"] if s["role"]=="d"}
    prefill={s["url"]:s for s in plan["servers"] if s["role"]=="p"}
    match = r["manifest_sha256"]==y["manifest_sha256"] and r["workload"]==y["workload"]
    outputs = r["rows"]
    rows = y["rows"]
    cuts = y.get("cancellation_replays",[])
    first=[]
    exact=normal=eos=rejections=consistent=0
    routes=Counter()
    observed_k=Counter()
    observed_k_mismatches=[]
    for i,(a,b) in enumerate(zip(outputs,rows)):
        same = all(a[k]==b[k] for k in ("id","prompt_sha256","expected_output_tokens","natural"))
        match &= same
        if cancel and i<len(cuts):
            u=cuts[i]
            if (not b.get("explicit_cancellation",{}).get("closed")
                    or not b["output_ids"] or b["output_ids"]!=a["output_ids"][:len(b["output_ids"])]
                    or b.get("emitter_target")!=u.get("emitter_target") or u["id"]!=b["id"]):
                same=False
            b=u
        normal += b["status"]=="OK" and a["status"]=="OK"
        route=b.get("routing") or {}
        w=candidates.get(b.get("emitter_target"))
        if w and b.get("p_target") in prefill:
            c=w["cmd"]
            spec=json.loads(c[c.index("--speculative-config")+1])
            if (route.get("dv_k")==w["phase11_worker_k"]==spec["num_speculative_tokens"]
                    and route.get("dv_gpu")==w["gpu"] and (b.get("handoff") or {}).get("block_entries",0)>0):
                consistent += 1
                routes[prefill[b["p_target"]]["gpu"],w["gpu"],route["dv_k"]] += 1
        ob=b.get("speculative_decoding") or {}
        if w and ob.get("num_spec_steps",0)>0:
            seen=ob.get("num_spec_tokens")
            if seen==w["phase11_worker_k"]:
                observed_k[w["gpu"],seen]+=1
            else:
                observed_k_mismatches.append(dict(ordinal=i,expected=w["phase11_worker_k"],observed=seen))
        rejections += (ob.get("num_draft_tokens",0)>ob.get("num_accepted_draft_tokens",0))
        ok=(same and b["status"]==a["status"]=="OK" and bool(b["output_ids"])
            and b["output_ids"]==a["output_ids"])
        exact += ok
        eos += ok and b["natural"] and b.get("finish_reason")=="stop"
        if not ok:
            x,z=a["output_ids"],b["output_ids"]
            first.append(dict(ordinal=i,id=b["id"],expected=len(x),observed=len(z),
                first_difference=next((j for j,(s,t) in enumerate(zip(x,z)) if s!=t),min(len(x),len(z))),
                status=b["status"],error=b.get("error")))
    across=match and len(outputs)==len(rows)==normal==exact==consistent and bool(rows)
    balanced=set(routes)=={(p["gpu"],d["gpu"],d["phase11_worker_k"])
                           for p in prefill.values() for d in candidates.values()}
    complete_cancel=not cancel or (len(cuts)==len(candidates) and y["all_cuts_observed"]
                                  and y["siblings_complete"])
    k_gate=(not observed_k_mismatches and
            set(observed_k)=={(w["gpu"],w["phase11_worker_k"]) for w in candidates.values()})
    gate=across and (balanced or cancel) and complete_cancel and rejections>0 and k_gate
    return dict(qualified=gate,status="QUALIFIED_GREEDY" if gate else "HOLD_CORRECTNESS",
        source=str(variant),reference=str(reference),source_sha256=digest(variant),
        reference_sha256=digest(reference),method=y["method"],workload=y["workload"],
        layout=y["layout"],physical_gpus=sorted(s["gpu"] for s in plan["servers"]),
        producer_k=y["k"],worker_ks=[w["phase11_worker_k"] for w in candidates.values()],
        offered=len(rows),normal=normal,exact=exact,matched_input_contract=match,
        valid_handoffs=consistent,eos_completions=eos,requests_with_rejections=rejections,
        observed_k_match=bool(k_gate),observed_k_mismatches=observed_k_mismatches,
        observed_k_counters=[dict(gpu=g,k=k,requests=n) for (g,k),n in sorted(observed_k.items())],
        all_pairs_exercised=balanced,cancellation_replay_count=len(cuts),
        all_cuts_and_replays_complete=complete_cancel,first_divergences=first,
        routes=[dict(p_gpu=p,dv_gpu=d,k=k,requests=n) for (p,d,k),n in sorted(routes.items())],
        scope="Same-TP Target AR, batch-invariant Greedy. Rejection counters witness rejected drafts. "
              "Successful replay checks user-visible restart, not device buffer contents.")


def reference_repeat(a, b):
    """Fail closed if two independent same-TP AR runs do not agree."""
    p, q = map(read, (a,b))
    rows, other = p.get("rows",[]), q.get("rows",[])
    same_meta=all(p.get(k)==q.get(k) for k in ("workload","manifest_sha256"))
    fixed=("id","prompt_sha256","expected_output_tokens","natural")
    matches=[all(x.get(k)==y.get(k) for k in fixed) and x["status"]==y["status"]=="OK"
             and bool(x["output_ids"]) and x["output_ids"]==y["output_ids"]
             for x,y in zip(rows,other)]
    differences=[]
    for i,(u,v) in enumerate(zip(rows,other)):
        if matches[i]:
            continue
        x,y=u["output_ids"],v["output_ids"]
        differences.append(dict(ordinal=i,input_tokens=u.get("input_tokens"),
            output_tokens_a=len(x),output_tokens_b=len(y),status_a=u["status"],status_b=v["status"],
            common_prefix=next((j for j,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))))
    plan_a,plan_b=[read(x.parent/"plan.json") for x in (a,b)]
    def tp(plan):
        return {int(x.get("target_tp",1)) for x in plan["servers"] if x["role"] in {"agg","d"}}
    exact=(a.resolve()!=b.resolve() and a.parents[1]!=b.parents[1] and same_meta
           and len(tp(plan_a))==1 and tp(plan_a)==tp(plan_b)
           and p.get("method")==q.get("method")=="ar"
           and p.get("correctness_only") and q.get("correctness_only")
           and len(rows)==len(other)>0 and all(matches))
    return dict(qualified=bool(exact),workload=p.get("workload"),offered=len(rows),
                exact=sum(matches),different_ordinals=[i for i,m in enumerate(matches) if not m],
                divergence_receipts=differences,
                target_tp=sorted(tp(plan_a)),
                references=[str(a),str(b)],references_sha256=[digest(a),digest(b)])


def suite(entries):
    """Create a registry from exact observed vectors, not from a generic pass."""
    results=[]
    for entry in entries:
        a,b=map(Path,entry["references"])
        run=Path(entry["candidate"])
        cancel=Path(entry["cancel"]) if entry.get("cancel") else None
        missing=[str(x) for x in (a,b,run) if not x.is_file()]
        if missing:
            results.append(entry|dict(status="NOT_RUN",missing=missing))
            continue
        ar=reference_repeat(a,b)
        if entry.get("passthrough"):
            r=read(run)
            arm=read(run.parents[1].with_suffix(".phase11.json"))
            args=arm["args"]
            devices=list(map(int,args[args.index("--gpus")+1].split(",")))
            extra=dict(method=r["method"],workload=r["workload"],layout=r["layout"],
                       producer_k=r["k"],physical_gpus=sorted(devices),worker_ks=[r["k"]])
            parity=[]
            for ref in (a,b):
                try:
                    cell=evaluate_same_tp(ref,run)
                    gate=(cell["qualified"] and cell["budget"]==len(devices) and
                          "--batch-invariant" in args and "--correctness-only" in args)
                    parity.append(cell|extra|dict(qualified=gate))
                except (ValueError,KeyError) as exc:
                    parity.append(extra|dict(qualified=False,error=str(exc)))
        else:
            parity=[cmp(x,run) for x in (a,b)]
        pa=parity[0]
        cut=cmp(a,cancel,True) if cancel and cancel.is_file() and ar["qualified"] else None
        same_cut=(cut and cut["qualified"] and all(pa.get(k)==cut.get(k) for k in
                  ("method","workload","layout","producer_k","physical_gpus","worker_ks")))
        good=ar["qualified"] and all(r["qualified"] for r in parity)
        status=("QUALIFIED_GREEDY" if good else
                "HOLD_AR_REPRODUCIBILITY" if not ar["qualified"] else "HOLD_CORRECTNESS")
        results.append(entry|{k:pa.get(k) for k in (
            "method","workload","layout","producer_k","physical_gpus","worker_ks")}|
            dict(status=status,ar_repeat=ar,exact_parity=parity,
                 cancellation=cut,cancellation_qualified=bool(same_cut)))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pair",action="append",nargs=2,type=Path)
    modes.add_argument("--suite",type=Path)
    p.add_argument("--cancel",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.suite:
        rows=suite(read(a.suite))
        write(a.out,rows)
        print([(r["status"],r.get("method"),r.get("workload"),r.get("worker_ks"),
                r.get("cancellation_qualified")) for r in rows],flush=True)
        return
    rows=[]
    for source,candidate in a.pair:
        if source.is_file() and candidate.is_file():
            rows.append(cmp(source,candidate,a.cancel))
        else:
            rows.append(dict(qualified=False,status="NOT_RUN",reference=str(source),source=str(candidate)))
    write(a.out,rows)
    print([(x["status"],x.get("method"),x.get("workload"),x.get("exact"),x.get("offered"))
           for x in rows],flush=True)


if __name__=="__main__":
    main()
