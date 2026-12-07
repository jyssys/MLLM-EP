"""Reuse an unchanged decision after a recorded timeout before GPU reservation."""

import argparse
import json
from pathlib import Path
from time import time

from .optimizer import save, sha


def renew(root,source,new,out):
    data=json.loads(source.read_text())
    if data["scope"]!="BLIND_FINAL_PLACEMENT_RECEIPT" or len(data["native_starts"])!=1:
        raise ValueError("The retry must be a single previously sealed held-out start.")
    previous,plan=next(iter(data["native_starts"].items()))
    if (new==previous or not new.startswith(data["cell"]["workload"]["pair"]+"_") or
            any(not(ch.isascii() and (ch.isalnum() or ch=="_")) for ch in new)):
        raise ValueError("Use a new scope ID for the same recorded model pair.")
    lease=root/"leases"/(previous+".json")
    status=json.loads(lease.read_text())
    if (status["status"]!="BLOCKED" or status.get("started_epoch") is not None
            or not status.get("error","").startswith(("TimeoutError:","BlockingIOError:"))
            or (root/previous).exists()):
        raise ValueError("A replacement requires an exact pre-reservation timeout and no Native output.")
    out.mkdir(parents=True,exist_ok=False)
    data.update(native_starts={new:plan},reservation_recovery=dict(prior_scope=previous,
        original_seal=str(source),original_seal_sha256=sha(source),original_lease_sha256=sha(lease),
        reason=status["error"],replacement_epoch=time(),
        limit="No change to decisions, trace, physical GPU IDs, ports, or serving code."))
    save(out/"frozen_receipt.json",data)
    save(out/(new+".json"),plan["cases"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","original","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--name",required=True)
    a=p.parse_args()
    renew(a.root,a.original,a.name,a.out)


if __name__=="__main__":
    main()
