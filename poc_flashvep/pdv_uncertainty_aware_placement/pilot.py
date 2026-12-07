"""Declare native calibration controls independent of the new selectors."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import PAIRS, arm, suite


CALIBRATION = {
    "m1": (
        ("math", "beam", 4, 1, 32, 1.25),
        ("omni", "beam", 4, 1, 32, .80),
        ("math", "bon", 4, 1, 24, 1.25),
        ("omni", "beam", 2, 4, 24, .80),
    ),
    "m3": (
        ("math", "beam", 4, 1, 32, .95),
        ("omni", "beam", 4, 1, 32, .65),
        ("omni", "beam", 4, 2, 32, .65),
        ("math", "beam", 2, 4, 24, .95),
    ),
    "m2": (("math", "bon", 2, 1, 16, .14), ("omni", "beam", 2, 4, 16, .10)),
    "m4": (("math", "bon", 2, 1, 16, .11), ("omni", "beam", 2, 4, 16, .08)),
    "m5": (("math", "beam", 2, 1, 24, .8), ("omni", "beam", 2, 1, 24, .6)),
}


def begin(pair, port):
    generative = pair in ("m2", "m4")
    tasks = []
    for i, (data, search, width, interval, count, qps) in enumerate(CALIBRATION[pair]):
        tasks.append(arm(f"{data}_{search}{width}_g{interval}", pair, algorithm=search,
                         width=width, verify_every=interval, qps=qps, count=count,
                         manifest=f"pdvu_{data}_cal", warm=12 if generative else 24,
                         arrival_seed=712733+i, extra=() if generative else ("--warm-open-loop",)))
    worker = PAIRS[pair].worker_args()
    if pair == "m4":
        worker += ["--gen-tp", "1", "--v-tp", "1", "--v-utilization", "0.47"]
    return suite(pair, {"gen_v": "pd,v"}, tasks, port=port, settings={"gen_v": worker})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", choices=CALIBRATION, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new calibration receipt.")
    save(a.out, begin(a.pair, a.port))


if __name__ == "__main__":
    main()
