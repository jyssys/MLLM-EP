"""Account completed physical comparisons from the immutable run archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..sd_pdv_phase7.common import digest, read, write
from . import accounting


NATIVE=("pd","2p_1dv")
REMOTE=("pv_shared_ref","2pv_1d")


def pairs(raw,selected):
    for folder in sorted((raw/"runs").iterdir()):
        if selected and folder.name not in selected:
            continue
        meta=folder/"phase6_observer.json"
        if not meta.is_file() or read(meta)["observer"]!="cupti":
            continue
        native=[folder/x for x in NATIVE if (folder/x).is_dir()]
        remote=[folder/x for x in REMOTE if (folder/x).is_dir()]
        if len(native)==len(remote)==1:
            yield folder.name,native[0],remote[0]


def run(job):
    name,native,remote,out=job
    try:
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
    a=p.parse_args()
    a.out.mkdir(parents=True)
    jobs=[(*row,a.out) for row in pairs(a.raw,set(a.run))]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        statuses=list(pool.map(run,jobs))
    write(a.out/"analysis_receipt.json",statuses)
    for s in statuses:
        print(s,flush=True)


if __name__=="__main__":
    main()
