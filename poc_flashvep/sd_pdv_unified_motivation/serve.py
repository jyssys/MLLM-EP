"""Use the existing Graph PV/D runner with exactly one embedding intervention."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as plan
from ..sd_pdv_phase6 import serve as measured
from ..sd_pdv_phase7.common import write


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--embedding", choices=("on", "off"), required=True)
    p.add_argument("--verify-live-embedding", action="store_true")
    p.add_argument("--nsight-peer-observer", action="store_true")
    a, args = p.parse_known_args()

    def value(flag, default=None):
        return args[args.index(flag) + 1] if flag in args else default

    if value("--layouts") != "pv_d" or value("--batch", "8192") != "8192" or "--apc" in args:
        p.error("Use exactly two GPUs for Graph PV/D with APC off and a token budget of 8192.")
    if a.embedding == "off" and value("--method") != "dflash":
        p.error("The coalesced OFF intervention only supports block-parallel DFlash.")
    if value("--peer-transport", "packed") != "packed":
        p.error("Use the retained packed peer transport.")
    if a.verify_live_embedding and (a.embedding!="off" or value("--observer")!="off"):
        p.error("Live row equality is a blocking diagnostic for OFF, not a performance observer.")
    if a.nsight_peer_observer and value("--observer")!="host":
        p.error("Nsight peer tracing uses the host observer, not the in-process CUPTI collector.")
    out = Path(value("--out"))
    original = plan.servers

    def servers(cfg, layout, physical, port):
        workers = original(cfg, layout, physical, port)
        worker, = workers
        old = worker["cmd"]
        idx = old.index("--worker-cls") + 1
        worker["env"].update(SDUM_EMBEDDING=a.embedding, SDUM_OUT=str(out/layout),
                             SDUM_FALLBACK=str(int(old[idx].endswith("phase4.placed.Worker"))),
                             SDUM_LIVE_CHECK=str(int(a.verify_live_embedding)),
                             SDUM_NSIGHT_PEER=str(int(a.nsight_peer_observer)))
        worker["unified_embedding"] = a.embedding
        if value("--observer", "off") == "off":
            old[idx] = __package__+".worker.Clean"
        return workers

    sources = {f.name: sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")}
    try:
        with (patch.object(plan, "servers", servers), patch.object(measured, "__package__", __package__),
              patch.object(sys, "argv", [sys.argv[0], *args])):
            measured.main()
    finally:
        if out.is_dir():
            write(out/"unified_invocation.json", dict(embedding=a.embedding, options=args, source_sha256=sources,
                                                       live_embedding_diagnostic=a.verify_live_embedding,
                                                       nsight_peer_observer=a.nsight_peer_observer))


if __name__ == "__main__":
    main()
