"""Check physical profile outputs against batch-invariant TP1 Target AR."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase7.evaluation import csv_write


def key(row):
    return row["prompt_sha256"],row["input_tokens"],bool(row.get("natural"))


def references(raw):
    table=defaultdict(list)
    for root in sorted((raw/"runs").glob("ar_reference*")):
        info=root/"invocation.json"
        if not info.is_file() or "--batch-invariant" not in read(info)["argv"]:
            continue
        for inp in sorted(root.glob("*/0*_0.json")):
            data=read(inp)
            if data.get("method")!="ar" or not data.get("rows"):
                continue
            plan=read(inp.parent/"plan.json")
            if any(s.get("target_tp",1)!=1 for s in plan["servers"]):
                continue
            for r in data["rows"]:
                if r["status"]=="OK":
                    table[key(r)].append((r["expected_output_tokens"],tuple(r["output_ids"]),
                                           str(inp.relative_to(raw))))
    return table


def comparison(row,refs):
    natural=bool(row.get("natural"))
    cap=row["expected_output_tokens"]
    choices=refs.get(key(row),[])
    if natural:
        found=[(c,t,src) for c,t,src in choices if c==cap]
    else:
        found=[(c,t[:cap],src) for c,t,src in choices if c>=cap and len(t)>=cap]
    tokens={v for _,v,_ in found}
    if len(tokens)>1:
        return "CONFLICTING_AR",set()
    if not tokens:
        return "NO_REFERENCE",set()
    cited={src for _,_,src in found}
    if row["status"]!="OK" or tuple(row["output_ids"])!=next(iter(tokens)):
        return "MISMATCH",cited
    return ("EXACT_CONTRACT" if any(c==cap for c,_,_ in found) else "EXACT_FIXED_CAP_PREFIX"),cited


def scan(raw,refs):
    for root in sorted((raw/"runs").iterdir()):
        info=root/"invocation.json"
        done=root/"phase6_observer.json"
        if not root.is_dir() or not info.is_file() or not done.is_file():
            continue
        if read(done)["observer"]!="cupti" or "--batch-invariant" not in read(info)["argv"]:
            continue
        for inp in sorted(root.glob("*/0*_1.json")):
            data=read(inp)
            rows=data.get("rows") or []
            if not rows or data.get("method") not in ("dflash","eagle3"):
                continue
            modes=defaultdict(int)
            sources=set()
            for row in rows:
                outcome,referenced=comparison(row,refs)
                modes[outcome]+=1
                sources.update(referenced)
            exact=modes["EXACT_CONTRACT"]+modes["EXACT_FIXED_CAP_PREFIX"]
            yield dict(run=root.name,layout=inp.parent.name,qps=data["qps"],method=data["method"],k=data["k"],
                       profiled_requests=len(rows),exact_output_sequences=exact,
                       exact_same_contract=modes["EXACT_CONTRACT"],exact_fixed_cap_prefix=modes["EXACT_FIXED_CAP_PREFIX"],
                       missing_target_reference=modes["NO_REFERENCE"],ambiguous_target_reference=modes["CONFLICTING_AR"],
                       mismatches=modes["MISMATCH"],references=sorted(sources),
                       fully_referenced=exact==len(rows),profile_source=str(inp.relative_to(raw)),
                       scope="Target AR TP1, identical input hash and fixed-output prefix or same natural contract. "
                             "The token reference can come from a different arrival trace.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    matches=list(scan(a.raw,references(a.raw)))
    write(a.out/"same_tp_reference.json",matches)
    csv_write(a.out/"same_tp_reference.csv",matches)
    print("Target AR validation arms",len(matches),flush=True)


if __name__=="__main__":
    main()
