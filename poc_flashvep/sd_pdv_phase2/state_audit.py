"""Check accepted prefixes and actual cancellation receipts from capped runs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import read
from .review import write_json


def audit(logs,paths,eos):
    outcome=Counter()
    prefixes=[]
    finished=set()
    tested=0
    for log in logs:
        with log.open() as stream:
            for line in stream:
                entry=json.loads(line)
                if entry["kind"]=="finish":
                    finished.update(entry["rows"])
                    continue
                if entry["kind"]!="sample":
                    continue
                for row in entry["rows"]:
                    drafted=row["verified"]
                    accepted=drafted-row["rejected"]
                    if drafted<=0:
                        continue
                    if accepted==0:
                        outcome["first_rejected"]+=1
                    elif accepted==drafted:
                        outcome["all_accepted"]+=1
                    elif 0<accepted<drafted:
                        outcome["middle_rejected"]+=1
                    else:
                        outcome["invalid_derived_lengths"]+=1
                        continue
                    if len(row["committed"])>=accepted:
                        tested+=1
                        if row["committed"][:accepted]!=row["input_suffix"][:accepted]:
                            prefixes.append(dict(request=row["request"],step=entry["step"],log=str(log)))
                    if any(token in eos for token in row["committed"][:accepted]):
                        outcome["accepted_eos_within_draft_block"]+=1
    cancelled=[]
    for f in paths:
        data=read(f)
        s=data.get("expected_cancellation")
        if not s or not data["rows"]:
            continue
        partial=data["rows"][0]
        replay=s["refill"]
        ids=[partial[key] for key in ("emitter_id","requested_id") if partial.get(key)]
        cancelled.append(dict(file=str(f),client_closed=s["closed"],n_emitted=s["emitted_before_close"],
                              engine_finish_seen=any(any(k in item for k in ids) for item in finished),
                              siblings_complete=s["siblings_complete"],reissued_complete=replay["status"]=="OK",
                              prefix_preserved=s["retained_prefix"]==replay["output_ids"][:len(s["retained_prefix"])]))
    return dict(verification_outcomes=dict(outcome),prefixes_checked=tested,
                prefix_mismatches=prefixes,cancellation=cancelled)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--eos",default="151645,151643",help="Comma-separated IDs from the served generation config")
    a=p.parse_args()
    write_json(a.out,{layout.name:audit(layout.glob("rounds-*.jsonl"),
                  layout.glob("0*_0.json"),set(map(int,a.eos.split(","))))
                  for layout in sorted(a.run.iterdir()) if layout.is_dir()})


if __name__=="__main__":
    main()
