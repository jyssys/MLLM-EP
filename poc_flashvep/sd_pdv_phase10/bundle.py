"""Rebuild the analysis bundle from immutable serving and fit receipts."""

import argparse
from pathlib import Path
import subprocess
import sys

from ..sd_pdv_phase7.common import digest, read, write


def export_correctness(out, joined=None):
    gates=joined if joined is not None else read(out/"qualification_receipts.json")
    write(out/"correctness_receipts.json",dict(
        native=gates["native_correctness"],tensor_parallel=gates["tp_correctness"],
        physical_target_ar=gates["physical"]["new_accuracy"],
        frozen_evaluation_lock_hashes=gates["holdout_locks"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","phase7","phase8","phase9","historical","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--with-preservation",action="store_true",
                   help="Check original worktrees, process state, and final restore receipt on this host.")
    a=p.parse_args()
    a.out.mkdir()
    ledger=[]
    def run(module, *args):
        cmd=[sys.executable,"-B","-m",__package__+"."+module,*map(str,args)]
        ledger.append(cmd)
        subprocess.run(cmd,check=True)
    raw=a.raw
    gate_flags=lambda files: [z for f in files if f.is_file() for z in ("--correctness",f)]
    locks=[d.parent for d in sorted(raw.glob("sealed*/selection_lock.json"))]
    native_gates=gate_flags([raw/"correctness_g5.json",raw/"correctness_g4.json"])
    tp_gates=gate_flags([raw/"correctness_tp2.json",raw/"correctness_tp4.json"])
    run("motivation","--raw",raw,"--previous",a.phase8,"--accounted",raw/"accounted_final",
        "--out",a.out/"motivation")
    run("architecture","--raw",raw,"--history",a.historical,"--reuse",a.phase7,"--reuse",a.phase9,
        "--out",a.out/"architecture")
    run("headroom","--raw",raw,"--prior",a.phase7/"sealed"/"candidate_registry.json",
        *native_gates,"--out",a.out/"headroom")
    run("heldout","--raw",raw,*[v for k in locks for v in ("--sealed",k)],"--out",a.out/"heldout")
    run("external_eval","--raw",raw,*tp_gates,"--out",a.out/"external")
    run("plotting","--motivation",a.out/"motivation","--architecture",a.out/"architecture",
        "--headroom",a.out/"headroom","--heldout",a.out/"heldout","--external",a.out/"external",
        "--previous",a.phase8/"tables_final","--out",a.out/"figures")
    if a.with_preservation:
        run("release","--raw",raw,"--out",a.out/"audit")
    joined=dict(physical=read(a.out/"motivation"/"qps_qualification_receipts.json"),
        native_correctness=dict((x.name,read(x)) for x in (
            raw/"correctness_g4.json",raw/"correctness_g5.json") if x.is_file()),
        tp_correctness=read(a.out/"external"/"tp_correctness_receipts.json"),
        holdout_locks={x.name:digest(x/"selection_lock.json") for x in locks})
    write(a.out/"qualification_receipts.json",joined)
    export_correctness(a.out,joined)
    write(a.out/"analysis_commands.json",ledger)


if __name__=="__main__":
    main()
