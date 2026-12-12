"""Attach the Phase IX scheduler to existing serving launch plans."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as layout_server
from ..sd_pdv_phase6 import serve as pinned
from ..sd_pdv_phase7.common import write
from .policy import Config, POLICIES


def main():
    opt = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    opt.add_argument("--p9-policy", choices=POLICIES, required=True)
    opt.add_argument("--p9-prefill-cap", type=int, default=8192)
    opt.add_argument("--p9-verify-cap", type=int, default=0)
    opt.add_argument("--p9-sample", type=int, default=0)
    opt.add_argument("--p9-burst", type=float, default=150.)
    opt.add_argument("--p9-tpot", type=float, default=33.)
    opt.add_argument("--p9-aging", type=float, default=750.)
    opt.add_argument("--p9-floor", type=int, default=512)
    opt.add_argument("--p9-prior", type=float, default=.20)
    opt.add_argument("--p9-producer", action="store_true")
    opt.add_argument("--p9-decision-tag", default="")
    flags, args = opt.parse_known_args()
    if flags.p9_sample < 0 or flags.p9_verify_cap < 0:
        opt.error("The sample stride and verify cap cannot be negative.")
    configuration = Config(mode=flags.p9_policy, prefill=flags.p9_prefill_cap, gap=flags.p9_burst,
                           tpot=flags.p9_tpot, aging=flags.p9_aging, floor=flags.p9_floor,
                           prior=flags.p9_prior)
    out = Path(args[args.index("--out")+1])
    original_main = layout_server.main
    argv = tuple(sys.argv)
    sources = {k: sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
               for k in ("policy.py", "scheduler.py", "serve.py")}

    def intercept_main():
        native_plan = layout_server.servers

        def servers(a, layout, physical, port):
            plan = native_plan(a, layout, physical, port)
            for server in plan:
                role = server["role"]
                cfg = configuration if role != "p" or flags.p9_producer else Config()
                verify = flags.p9_verify_cap if role != "p" else 0
                if cfg.mode == "native" and not flags.p9_sample and not verify:
                    continue
                cmd = server["cmd"]
                entry = __package__ + ".scheduler.native"
                if "--scheduler-cls" in cmd:
                    cls = cmd[cmd.index("--scheduler-cls")+1]
                    if cls != "poc_flashvep.sd_pdv_phase4.shared_draft.GreedyScheduler":
                        raise ValueError(f"Unqualified scheduler combination: {cls}")
                    entry = __package__ + ".scheduler.StreamingSharedScheduler"
                pinned.put_flag(cmd, "--scheduler-cls", entry)
                trace = out/layout/f"sd9-scheduler-gpu{server['gpu']}.jsonl"
                server["env"].update(SD9_POLICY=json.dumps(asdict(cfg)), SD9_TRACE=str(trace),
                                     SD9_ROLE=role, SD9_GPU=str(server["gpu"]),
                                     SD9_SAMPLE_EVERY=str(flags.p9_sample), SD9_VERIFY_CAP=str(verify))
                server["phase9_scheduler"] = dict(entry=entry, config=asdict(cfg), sample=flags.p9_sample,
                                                   verify_cap=verify, source_sha256=sources)
            return plan

        with patch.object(layout_server, "servers", servers):
            return original_main()

    try:
        with (patch.object(sys, "argv", [sys.argv[0], *args]),
              patch.object(layout_server, "main", intercept_main)):
            pinned.main()
    finally:
        if out.is_dir():
            write(out/"phase9_policy.json", dict(args=list(argv), config=asdict(configuration),
                  sample_every=flags.p9_sample, verify_cap=flags.p9_verify_cap,
                  producer=flags.p9_producer, source_sha256=sources, decision_tag=flags.p9_decision_tag))


if __name__ == "__main__":
    main()
