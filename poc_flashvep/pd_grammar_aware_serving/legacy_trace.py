"""Count executed legacy scheduler batches and tie re-entry to accepted jumps."""
from argparse import ArgumentParser
import ast
from collections import Counter
import json
from pathlib import Path
import re

from ..pd_tts_salience_workload_reduction.serve import sha, write


def parse(lines):
    pending=Counter()
    by_mode=Counter()
    tokens=Counter()
    jumps=[]
    appends=[]
    events=[]
    for line in lines:
        if (hit:=re.search(r"PDV_JUMP rid=([^ ]+) prior=(\d+) new=(\d+)",line)):
            request,prev,after=hit.groups()
            if "-run-" not in request:
                continue
            signed=int(after)-int(prev)
            pending[request]+=1
            jumps.append(dict(request=request,prior=int(prev),new=int(after),net_tokens=signed))
        if (hit:=re.search(r"PDV_FORWARD clock=([.\d]+) mode=(\w+) requests=(\[.*\]) lengths=(\[.*\])",line)):
            stamp,mode,ids,lens=hit.groups()
            regs=list(zip(ast.literal_eval(ids),ast.literal_eval(lens),strict=True))
            if any("-run-" in rid for rid,_ in regs):
                by_mode[mode]+=1
                events.append(dict(clock=float(stamp),mode=mode,requests=regs))
            for rid,n in regs:
                if "-run-" not in rid:
                    continue
                tokens[mode]+=n
                if pending[rid] and mode in {"EXTEND","MIXED"}:
                    appends.append(dict(request=rid,input_rows=n,clock=float(stamp),mode=mode))
                    pending[rid]-=1
    return dict(batches=by_mode,input_rows=tokens,completed_jumps=jumps,append_batches=appends,
                accepted_without_observed_reentry=+pending,forward_events=events)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.log.open() as source:
        result=parse(source)
    result.update(scope="DIAGNOSTIC_SCHEDULER_ISSUED",log_sha256=sha(a.log))
    write(a.out,result)
    print(json.dumps({k:len(v) if isinstance(v,list) else v for k,v in result.items()}))


if __name__=="__main__":
    main()
