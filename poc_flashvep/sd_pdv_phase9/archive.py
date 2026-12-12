"""Preserve prompt-free results, source digests, and the GPU ledger."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.archive import html_figures, html_table, inventory


def prior_comms(previous, dest):
    keep={"confirm_bridge_1k1024_r2","dflash_k15_32k64_initial_only_bi"}
    with (previous/"communication_requests.csv").open(encoding="utf-8") as fp:
        rows=[r|dict(source_phase="VIII",phase9_scope="REUSED_QUALIFIED_PRIOR_MEASUREMENT")
              for r in csv.DictReader(fp) if r["run"] in keep and r["evidence"].startswith("QUALIFIED_")]
    csv_write(dest,rows or [dict(phase9_scope="UNMEASURED")])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","tables","figures","previous","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--receipt",type=Path,action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True)
    for path in sorted(a.tables.iterdir())+a.receipt:
        if path.suffix in {".csv",".json"}:
            target=a.out/path.name
            if target.exists():
                raise ValueError(f"Duplicate release receipt: {target.name}")
            copy2(path,target)
    count=inventory(a.raw,a.out)
    roots=sorted(p for p in a.raw.iterdir() if p.is_dir() and
                (p.name.startswith("frozen_") or p.name.startswith("mixed_")))
    with (a.out/"input_bank_sha256.tsv").open("x",encoding="utf-8") as stream:
        stream.write("path\tbytes\tsha256\n")
        for root in roots:
            for f in sorted(root.rglob("*.json")):
                stream.write(f"{f.relative_to(a.raw)}\t{f.stat().st_size}\t{digest(f)}\n")
    prior_comms(a.previous,a.out/"communication_requests.csv")
    # The independent host/CUDA observer cannot produce a physical D/V
    # boundary. Keep these reused rows separate from its timestamps.
    figs=a.out/"figures"
    figs.mkdir()
    for f in sorted(a.figures.iterdir()):
        if f.suffix in {".pdf",".png",".txt",".html"}:
            copy2(f,figs/f.name)
    html_figures(figs)
    html_table(a.out/"online_serving.csv",figs/"online_serving.html")
    write(a.out/"release_sha256.json",[dict(name=str(f.relative_to(a.out)),bytes=f.stat().st_size,
           sha256=digest(f)) for f in sorted(a.out.rglob("*")) if f.is_file()])
    print("Raw file checksums:",count,flush=True)


if __name__=="__main__":
    main()
