"""Account completed physical comparisons from the immutable run archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import sleep, time

from ..sd_pdv_phase7.common import digest, read, write
from . import accounting


NATIVE=("pd","2p_1dv")
REMOTE=("pv_shared_ref","2pv_1d")


def pairs(raw,selected):
    for folder in sorted((raw/"runs").iterdir()):
        if selected and folder.name not in selected:
            continue
        meta=folder/"phase6_observer.json"
        if not meta.is_file() or time()-meta.stat().st_mtime<2 or read(meta)["observer"]!="cupti":
            continue
        native=[folder/x for x in NATIVE if (folder/x).is_dir()]
        remote=[folder/x for x in REMOTE if (folder/x).is_dir()]
        if len(native)==len(remote)==1:
            yield folder.name,native[0],remote[0]


def run(job):
    name,native,remote,out=job
    try:
        for arm in (native,remote):
            cohorts=list(arm.glob("0*_1.json"))
            if len(cohorts)!=1:
                fail=arm.parent/"arm_failures.json"
                return dict(run=name,status="ACCOUNTING_HOLD",arm=arm.name,
                            reason=f"Expected one physical cohort. Observed {len(cohorts)}.",
                            raw_failure_receipt=str(fail) if fail.is_file() else None,
                            raw_dispatch_log=str(arm.parent.with_name(arm.parent.name+".dispatch.log")))
        d=accounting.compare(native,remote)
        filename=out/(name+".json")
        d["analysis_source_sha256"]=dict(
            accounting=digest(Path(accounting.__file__)),review=digest(Path(__file__)))
        write(filename,d)
        return dict(run=name,status="ACCOUNTED",file=str(filename),qualified=d["qualified"],
                    observed_requests=len(d["pairs"]),
                    same_shape_cycles=sum(x["same_shape_cycles"] for x in d["pairs"]))
    except (FileNotFoundError,ValueError,KeyError,RuntimeError,AssertionError,TypeError) as e:
        return dict(run=name,status="ACCOUNTING_HOLD",reason=f"{type(e).__name__}: {e}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",action="append",default=[])
    p.add_argument("--workers",type=int,default=3,choices=(1,2,3,4))
    p.add_argument("--watch-until-epoch",type=float)
    p.add_argument("--stop-file",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    seen=set()
    statuses=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        while True:
            jobs=[(*row,a.out) for row in pairs(a.raw,set(a.run)) if row[0] not in seen]
            for s in pool.map(run,jobs):
                seen.add(s["run"])
                statuses.append(s)
                if a.watch_until_epoch:
                    with (a.out/"observation_status.jsonl").open("a",encoding="utf-8") as out:
                        out.write(json.dumps(s,sort_keys=True)+"\n")
                print(s,flush=True)
            if (not a.watch_until_epoch or time()>=a.watch_until_epoch
                    or a.stop_file and a.stop_file.exists()):
                break
            sleep(25)
    write(a.out/"analysis_receipt.json",statuses)


if __name__=="__main__":
    main()
