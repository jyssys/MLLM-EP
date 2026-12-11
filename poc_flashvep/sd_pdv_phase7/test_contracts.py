"""Freeze evaluation inputs and arrivals before any deployment is selected."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random
from time import time

from .common import digest, read, write
from .history_builder import frozen_bank
from .latency_predictor import SLO


class BurstyRandom(random.Random):
    """Independent exponential gaps with alternating groups of eight rates."""

    def __init__(self,seed):
        super().__init__(seed)
        self.gap=0

    def expovariate(self, lambd=1.0):
        scale=.30 if (self.gap//8)%2==0 else 1.70
        self.gap+=1
        return super().expovariate(lambd)*scale


def scheduled(n, rate, arrival, seed):
    if arrival not in ("poisson","constant","bursty"):
        raise ValueError("Unknown arrival pattern.")
    rng=BurstyRandom(seed) if arrival=="bursty" else random.Random(seed)
    values=[0.]
    for _ in range(n-1):
        values.append(values[-1]+(1/rate if arrival=="constant" else rng.expovariate(rate)))
    return values


def compose(specs,split,out):
    entries=split["entries"]
    test={e["workload"]:e for e in entries if e["tier"]=="test"}
    cases=[]
    for s in specs:
        g=len(s["gpus"])
        if g!=len(set(s["gpus"])):
            raise ValueError("Physical device IDs must be unique.")
        path=Path(test[s["workload"]]["file"])
        if digest(path)!=test[s["workload"]]["sha256"]:
            raise ValueError("Input bank modified since document partitioning.")
        warm=s.get("warm",12)
        base=out/"banks"/s["case"]
        bank=base/(s["workload"]+".confirm.json")
        frozen_bank(path,bank,s["n"],warm,s["seed"]+1023)
        arrive=scheduled(s["n"],s["qps"],s["arrival"],s["seed"])
        cases.append(s|dict(budget=g,warm=warm,slo=asdict(SLO(**s.get("slo",{}))),
                           bank=str(bank),bank_sha256=digest(bank),parent_sha256=digest(path),
                           arrival_window_s=arrive[-1],arrival_schedule=arrive,
                           context=s.get("context",34816 if s["workload"]=="p32_short" else 18432),
                           unique_prompts=read(bank)["unique_measured_prompts"]))
    write(out/"test_manifest.json",dict(
        epoch=time(),cases=cases,
        access="Input bank, output contract, and arrival schedule only. No outcome fields."))
    for c in cases:
        print(c["case"],c["budget"],c["unique_prompts"],c["n"],round(c["arrival_window_s"],1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--specs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    compose(read(a.specs),read(a.split),a.out)


if __name__=="__main__":
    main()
