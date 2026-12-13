"""Read measured engine-init times from the Native worker logs."""

import argparse
import csv
from pathlib import Path
import re

from ..sd_pdv_phase7.common import digest
from ..sd_pdv_phase7.evaluation import csv_write


INIT=re.compile(r"init engine \(profile, create kv cache, warmup model\) took "
                r"(\d+(?:\.\d+)?) s(?: \(compilation: (\d+(?:\.\d+)?) s\))?")


def read_run(root, row):
    for log in sorted(root.glob("*.log")):
        with log.open(encoding="utf-8",errors="replace") as stream:
            for number,line in enumerate(stream,1):
                event=INIT.search(line)
                if event:
                    yield dict(run=row["run"],layout=row["layout"],budget=row["budget"],
                        system=row.get("system"),method=row.get("method"),log=log.name,
                        source=str(log),line=number,source_sha256=digest(log),
                        engine_init_seconds=float(event[1]),
                        compilation_seconds=float(event[2]) if event[2] else None,
                        scope="Engine-reported profiling, KV allocation and graph/model warm-up. "
                              "Not process boot, client warm-up or dynamic reconfiguration.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("serving","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    seen=set()
    rows=[]
    for label in ("development_online","heldout_online_serving"):
        with (a.serving/(label+".csv")).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row.get("path") or row["run"] in seen:
                    continue
                seen.add(row["run"])
                rows.extend(read_run(Path(row["path"]).parent,row))
    a.out.mkdir()
    csv_write(a.out/"startup_cost.csv",rows or [{"evidence":"UNMEASURED"}])


if __name__=="__main__":
    main()
