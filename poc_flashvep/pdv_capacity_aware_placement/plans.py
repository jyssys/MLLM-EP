"""Freeze native serving requests, placements, and initial experiment plans."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    generator: str
    verifier: str
    model_kind: str
    g_kv: int
    v_kv: int
    g_seqs: int
    v_seqs: int

    @property
    def v_context(self):
        return 8192 if self.model_kind == "think" else 4096

    def worker_args(self):
        value = {
            "verifier": self.model_kind, "gen-kv": self.g_kv, "v-kv": self.v_kv,
            "gen-seqs": self.g_seqs, "v-seqs": self.v_seqs,
            "gen-batch": 4096, "v-batch": self.v_context, "v-context": self.v_context,
        }
        args = [s for key, value in value.items() for s in ("--" + key, str(value))]
        if self.model_kind == "llama":
            args.append("--v-enforce-eager")
        return args + ["--jit-monitor-verbose"]


PAIRS = {
    "m1": Pair("m", "p", "prm", 16, 8, 64, 48),
    "m2": Pair("m", "think", "think", 8, 12, 40, 40),
    "m3": Pair("m14", "p", "prm", 12, 8, 48, 48),
    "m4": Pair("m14", "think", "think", 8, 8, 40, 40),
    "m5": Pair("m14", "rm34", "llama", 12, 4, 48, 24),
}

TWO = {"agg2": "pdv,pdv", "gen_v": "pd,v", "p_dv": "p,dv", "pv_d": "pv,d"}


def arm(name, pair, *, algorithm="beam", width=4, verify_every=1, qps,
        count=64, manifest="cap_cal", warm=32, warm_manifest="cap_warm",
        arrival_seed=912109, extra=()):
    """The same arm object goes to every compared native layout."""
    if pair not in PAIRS or qps <= 0 or count <= 0 or warm < 0:
        raise ValueError("Use a known pair, a positive load and count, and a nonnegative warm-up.")
    p = PAIRS[pair]
    horizon = 420 if p.model_kind == "think" else 300
    values = (
        ("algorithm", algorithm), ("width", width), ("verify-every", verify_every),
        ("qps", qps), ("count", count), ("rounds", 8), ("fanout", 2),
        ("max-tokens", 1536), ("step-tokens", 512), ("context", 16384),
        ("warm", warm), ("warm-wave", warm or 1),
        ("warm-manifest", f"@runroot/workloads/{warm_manifest}.json"),
        ("verifier", p.model_kind), ("v-context", p.v_context),
        ("request-timeout", horizon), ("arrival-seed", arrival_seed),
    )
    args = [item for k, val in values for item in ("--" + k, str(val))]
    if p.model_kind == "think":
        args.extend(("--think-forced-decision", "--v-max-tokens", "4096"))
    return dict(name=name, manifest=manifest, args=args + ["--semantic-steps", *extra])


def suite(pair, layouts, arms, *, port, settings=None):
    rows = []
    if not layouts or not arms:
        raise ValueError("A native suite needs at least one layout and arm.")
    if port < 1024 or port + len(layouts) * 160 + 128 >= 32768:
        raise ValueError("Reserve a low loopback port block away from ephemeral ports.")
    for name, layout in layouts.items():
        args = PAIRS[pair].worker_args() if settings is None else settings.get(
            name, PAIRS[pair].worker_args())
        rows.append(dict(name=name, layout=layout, worker=args, arms=arms))
    rows[0]["suite_base_port"] = port
    return rows


def first(pair):
    if pair in ("m1", "m3"):
        seed = 912109
        rows = [
            arm("cot_low", pair, algorithm="cot", width=1, qps=1.5, count=32, arrival_seed=seed),
            arm("bon4_low", pair, algorithm="bon", qps=1.5, count=48, arrival_seed=seed),
            arm("bon4_medium", pair, algorithm="bon", qps=2.5, arrival_seed=seed),
            arm("beam4_g1_low", pair, qps=1.0, count=48, arrival_seed=seed),
            arm("beam4_g1_medium", pair, qps=2.5, arrival_seed=seed),
            arm("beam4_g1_high", pair, qps=4.0, arrival_seed=seed),
            arm("beam4_g4_medium", pair, verify_every=4, qps=2.5, arrival_seed=seed),
            arm("beam4_g4_high", pair, verify_every=4, qps=4.0, arrival_seed=seed),
        ]
        return TWO, rows
    if pair in ("m2", "m4"):
        seed = 912129
        return {n: TWO[n] for n in ("gen_v", "agg2", "pv_d")}, [
            arm("bon2_low", pair, algorithm="bon", width=2, qps=.12, count=16,
                warm=8, arrival_seed=seed),
            arm("beam2_g4_low", pair, width=2, verify_every=4, qps=.12, count=16,
                warm=8, arrival_seed=seed),
            arm("beam2_g2_pressure", pair, width=2, verify_every=2, qps=.18, count=16,
                warm=8, arrival_seed=seed),
        ]
    return {"gen_v": TWO["gen_v"]}, [
        arm("beam2_g1_low", pair, width=2, count=40, qps=.75),
        arm("beam2_g1_medium", pair, width=2, count=64, qps=2.5),
        arm("beam4_g1_medium", pair, width=4, count=64, qps=2.5),
        arm("bon4_medium", pair, algorithm="bon", qps=2.5),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", choices=PAIRS, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    layouts, arms = first(a.pair)
    with a.out.open("x") as f:
        json.dump(suite(a.pair, layouts, arms, port=a.port), f, indent=2)


if __name__ == "__main__":
    main()
