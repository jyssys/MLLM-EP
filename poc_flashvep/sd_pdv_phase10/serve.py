"""Check the common serving contract and launch one Phase X arm."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from time import time
from types import SimpleNamespace
from unittest.mock import patch

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_phase6 import serve as pinned
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.test_contracts import BurstyRandom


SOURCE_MODULES = (
    "sd_pdv_motivation_discovery/serve.py", "sd_pdv_phase4/serve.py",
    "sd_pdv_phase5/serve.py", "sd_pdv_phase5/native_tp.py", "sd_pdv_phase6/serve.py",
    "sd_pdv_phase6/cohort.py", "pd_prefill_acceleration_composability/benchmark.py",
    "sd_pdv_phase10/serve.py",
)


def source_manifest():
    root = Path(__file__).resolve().parents[1]
    return {part: digest(root / part) for part in SOURCE_MODULES}


def option(args, name, default=None):
    count = args.count(name)
    if count > 1:
        raise ValueError(f"Duplicate serving argument: {name}")
    return args[args.index(name)+1] if count else default


def check(args, flags, sources):
    out = Path(option(args, "--out"))
    if (option(args, "--batch") != "8192" or "--prefill-batch" in args or "--apc" in args
            or option(args, "--graph", "FULL_AND_PIECEWISE") != "FULL_AND_PIECEWISE"
            or any(token.startswith("--p9-") for token in args)):
        raise ValueError("Phase X uses the fixed 8192-token Native CUDA Graph contract.")
    if not flags.x_lock:
        if out.name.startswith("test_"):
            raise ValueError("A held-out arm requires a sealed selection.")
        return None
    if digest(flags.x_lock) != flags.x_digest:
        raise ValueError("The selection lock hash differs.")
    lock = read(flags.x_lock)
    registered = lock["arms"][out.name]
    bank = Path(registered["bank"])
    if (list(args) != registered["argv"] or digest(bank) != registered["bank_sha256"]
            or sources != lock["source_sha256"] or lock["sealed_epoch"] >= time()):
        raise ValueError("Held-out inputs, source, or command differ from the sealed selection.")
    return flags.x_digest


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--x-lock", type=Path)
    p.add_argument("--x-digest")
    flags, args = p.parse_known_args()
    out = Path(option(args, "--out"))
    sources = source_manifest()
    lock = check(args, flags, sources)
    write(out.with_suffix(".phase10.json"), dict(source_sha256=sources, args=args,
                                                lock_sha256=lock, epoch=time()))
    with ExitStack() as stack:
        arguments = list(args)
        if option(args, "--arrival", "poisson") == "bursty":
            arguments[arguments.index("--arrival")+1] = "poisson"
            stack.enter_context(patch.object(native, "random", SimpleNamespace(Random=BurstyRandom)))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *arguments]))
        pinned.main()


if __name__ == "__main__":
    main()
