"""Time single-family placement selection without launching Native workers."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from .optimizer import save, sha
from .protocol import predict


def timed(path, bundles, n, levels):
    rec=json.loads(path.read_text())
    model=bundles[rec["input_sha256"]["bundle"]]
    start=perf_counter()
    bundle=json.loads(model.read_text())
    load_ms=(perf_counter()-start)*1000.
    cell=rec["cell"]
    k=cell["top_k"]
    for level in levels:
        trials=[predict(bundle,dict(cell,levels=[level]),k=k) for _ in range(n)]
        choices={t["methods"][str(level)]["choice"] for t in trials}
        expected=rec["decisions"][str(k)]["methods"][str(level)]["choice"]
        if choices!={expected}:
            raise ValueError(f"The timed solver changed the registered zero-replay choice: {path}.")
        time=[p["decision_wall_ms"] for p in trials]
        yield dict(cell=cell["name"],level=level,pair=cell["workload"]["pair"],budget=cell["workload"]["budget"],
            top_k=k,source=str(path),seal_sha256=sha(path),bundle_sha256=rec["input_sha256"]["bundle"],
            bundle_load_ms=load_ms,first_prediction_ms=time[0],steady_prediction_ms=time[1:],
            steady_median_ms=median(time[1:]),choice=expected,**trials[0]["counts"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("seal","bundle"):
        p.add_argument("--"+name,type=Path,action="append",required=True)
    p.add_argument("--level",type=int,action="append",default=[])
    p.add_argument("--trials",type=int,default=7)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.trials<2:
        p.error("Use one first trial and at least one later trial.")
    models={sha(path):path for path in a.bundle}
    rows=[r for path in a.seal for r in timed(path,models,a.trials,a.level or [0,1])]
    save(a.out,dict(scope="MEASURED_CPU_MICROBENCHMARK",cpu_affinity=sorted(os.sched_getaffinity(0)),
        limit="One family per call. Timing includes candidate screening and baseline ranking. It excludes "
              "Python startup, prior profiling, model fitting, Native replays and service startup.",
        samples=rows))


if __name__=="__main__":
    main()
