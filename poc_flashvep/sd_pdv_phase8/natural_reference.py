"""Build and run a one-GPU Natural-EOS Target AR correctness reference."""

import argparse
from pathlib import Path
import signal
import sys

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_phase4.serve import serving_ports
from ..sd_pdv_phase7.common import digest, read, write


def unique_natural(rows, warm):
    def key(row):
        if not row.get("natural") or not row.get("prompt_sha256"):
            raise ValueError("Expected a hashed Natural-EOS request.")
        return row["prompt_sha256"],row["output_tokens"]

    seen={key(r) for r in rows[:warm]}
    out=list(rows[:warm])
    for row in rows[warm:]:
        k=key(row)
        if k not in seen:
            out.append(row)
            seen.add(k)
    return out


def prepare(a):
    b=read(a.source)
    if a.out.exists() or not 1 <= a.warm < len(b["rows"]) or b["workload"]!="w6":
        raise ValueError("Use a new path and a Natural-EOS LongBench source bank.")
    rows=unique_natural(b["rows"],a.warm)
    a.out.mkdir(parents=True)
    bank=a.out/"w6.ar_reference.json"
    write(bank,dict(workload="w6",split="ar_reference",dataset=b["dataset"],rows=rows),compact=True)
    write(a.out/"bank_receipt.json",dict(path=str(bank),sha256=digest(bank),
        source=str(a.source),source_sha256=digest(a.source),warm=a.warm,unique_eval=len(rows)-a.warm,
        scope="Target AR token reference only. Keep original prompt and output contract; deduplicate measured repeats."))
    print("Distinct AR token references",len(rows)-a.warm,flush=True)


def run(a):
    bank=a.bank/"w6.ar_reference.json"
    receipt=read(a.bank/"bank_receipt.json")
    if a.out.exists() or digest(bank)!=receipt["sha256"] or a.qps<=0:
        raise ValueError("Use an immutable reference bank, a new output and a positive offered rate.")
    a.gpus=[a.gpu]
    a.k=0
    a.method="ar"
    a.runner="v2"
    a.profile="none"
    a.detailed_spec=False
    a.producer_spec=False
    a.apc=False
    a.attention=None
    a.graph="FULL_AND_PIECEWISE"
    a.workloads=[("w6",a.qps)]
    a.split="ar_reference"
    a.pools=a.bank
    a.n=receipt["unique_eval"]
    a.warm=receipt["warm"]
    a.offset=a.cap=0
    a.arrival="constant"
    a.startup=420
    a.timeout=480
    a.context,a.batch,a.seqs,a.kv=18432,8192,32,24
    a.out.mkdir(parents=True)
    write(a.out/"invocation.json",dict(argv=sys.argv,gpus=a.gpus,scope="CORRECTNESS_ONLY",
        manifest_sha256={"w6":digest(bank)},source_sha256=digest(Path(__file__))))
    signal.signal(signal.SIGTERM,lambda *_:signal.raise_signal(signal.SIGINT))
    with serving_ports(a,a.port) as port:
        native.run_layout(a,"agg",port)
    result=read(a.out/"agg"/"00_w6_0.json")
    if result["summary"] is None or result["summary"]["completed"]!=a.n:
        raise RuntimeError("The AR reference has incomplete outputs.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--warm",type=int,default=8)
    p.add_argument("--gpu",choices=tuple("01234567"))
    p.add_argument("--qps",type=float,default=1.2)
    p.add_argument("--port",type=int,default=37880)
    p.add_argument("--seed",type=int,default=90741)
    p.add_argument("--batch-invariant",action="store_true")
    p.add_argument("--cache",type=Path)
    a=p.parse_args()
    if a.source and a.bank is None and a.gpu is None:
        prepare(a)
    elif a.source is None and all((a.bank,a.gpu,a.cache,a.batch_invariant)):
        run(a)
    else:
        p.error("Prepare a source bank, or run the registered one-GPU batch-invariant reference.")


if __name__=="__main__":
    main()
