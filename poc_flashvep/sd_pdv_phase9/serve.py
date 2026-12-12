"""Attach the Phase IX scheduler to existing serving launch plans."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from ..sd_pdv_phase4 import serve as layout_server
from ..sd_pdv_phase6 import serve as pinned
from ..sd_pdv_phase7.common import digest, read, write
from .policy import Config, POLICIES


def check_locked_arm(args, flags, configuration, sources):
    def one(flag, default=None):
        if args.count(flag)>1:
            raise ValueError(f"Duplicate option in a held-out arm: {flag}")
        return args[args.index(flag)+1] if flag in args else default

    out = Path(one("--out"))
    if not flags.p9_lock:
        if out.name.startswith("test_"):
            raise ValueError("Held-out runs require a frozen selection lock.")
        return None
    if not flags.p9_lock_digest or digest(flags.p9_lock)!=flags.p9_lock_digest:
        raise ValueError("The selection lock digest does not match.")
    lock = read(flags.p9_lock)
    arm = lock["arms"][out.name]
    if "native_arguments" in arm and list(args)!=arm["native_arguments"]:
        raise ValueError("The execution options differ from the frozen arm.")
    matching = {k: one("--"+k) for k in ("gpus","method","k","layouts","workloads","seed","arrival","n","warm","split")}
    if matching != arm["argv_contract"]:
        raise ValueError(f"The requested execution differs from the locked arm {out.name}.")
    if int(one("--batch","8192"))!=arm["static_global"] or (
            asdict(configuration)!=arm["policy_config"] or
            flags.p9_sample!=arm["sample_every"] or flags.p9_cuda_sample!=arm["cuda_sample"] or
            flags.p9_verify_cap!=arm["verify_cap"] or flags.p9_producer!=arm["policy_on_producer"] or
            flags.p9_decision_tag!=arm["tag"]):
        raise ValueError("The scheduler configuration differs from the lock.")
    work = matching["workloads"].split(":")[0]
    bank = Path(one("--pools"))/f"{work}.{matching['split']}.json"
    if str(bank)!=arm["bank"] or digest(bank)!=arm["bank_sha256"]:
        raise ValueError("The held-out input bank differs from the lock.")
    if sources!=lock["scheduler_source_sha256"]:
        raise ValueError("The scheduler source differs from the lock.")
    return flags.p9_lock_digest


def main():
    opt = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    opt.add_argument("--p9-policy", choices=POLICIES, required=True)
    opt.add_argument("--p9-prefill-cap", type=int, default=8192)
    opt.add_argument("--p9-verify-cap", type=int, default=0)
    opt.add_argument("--p9-sample", type=int, default=0)
    opt.add_argument("--p9-cuda-sample", type=int, default=0)
    opt.add_argument("--p9-burst", type=float, default=150.)
    opt.add_argument("--p9-tpot", type=float, default=33.)
    opt.add_argument("--p9-aging", type=float, default=750.)
    opt.add_argument("--p9-floor", type=int, default=512)
    opt.add_argument("--p9-prior", type=float, default=.20)
    opt.add_argument("--p9-producer", action="store_true")
    opt.add_argument("--p9-decision-tag", default="")
    opt.add_argument("--p9-lock", type=Path)
    opt.add_argument("--p9-lock-digest")
    flags, args = opt.parse_known_args()
    if flags.p9_sample < 0 or flags.p9_verify_cap < 0:
        opt.error("The sample stride and verify cap cannot be negative.")
    if flags.p9_cuda_sample < 0 or flags.p9_cuda_sample and ("--observer" in args and
            args[args.index("--observer")+1] != "off"):
        opt.error("Use nonnegative CUDA sampling without the older observer.")
    if flags.p9_cuda_sample and not flags.p9_sample:
        opt.error("CUDA spans require the matched scheduler observer.")
    configuration = Config(mode=flags.p9_policy, prefill=flags.p9_prefill_cap, gap=flags.p9_burst,
                           tpot=flags.p9_tpot, aging=flags.p9_aging, floor=flags.p9_floor,
                           prior=flags.p9_prior)
    out = Path(args[args.index("--out")+1])
    original_main = layout_server.main
    argv = tuple(sys.argv)
    payloads = {k: (Path(__file__).parent/k).read_bytes()
                for k in ("policy.py", "scheduler.py", "serve.py", "telemetry.py", "device_events.py")}
    sources = {k: sha256(v).hexdigest() for k,v in payloads.items()}
    decision_digest = check_locked_arm(args, flags, configuration, sources)
    arrival = args[args.index("--arrival")+1] if "--arrival" in args else "poisson"
    internal_args = list(args)
    if arrival=="bursty":
        internal_args[internal_args.index("--arrival")+1] = "poisson"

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
                                     SD9_SAMPLE_EVERY=str(flags.p9_sample), SD9_VERIFY_CAP=str(verify),
                                     SD9_CUDA_SAMPLE=str(flags.p9_cuda_sample))
                if flags.p9_cuda_sample:
                    if server.get("target_tp", 1) != 1:
                        raise ValueError("CUDA span sampling covers TP1.")
                    kind = "Native"
                    if "--worker-cls" in cmd:
                        worker = cmd[cmd.index("--worker-cls")+1]
                        if worker != "poc_flashvep.sd_pdv_phase4.shared_draft.Worker":
                            raise ValueError(f"Unqualified CUDA observer worker: {worker}")
                        kind = "Shared"
                    pinned.put_flag(cmd, "--worker-cls", __package__ + ".device_events." + kind)
                    server["env"]["SD9_CUDA_TRACE"] = str(out/layout/f"sd9-cuda-gpu{server['gpu']}.jsonl")
                server["phase9_scheduler"] = dict(entry=entry, config=asdict(cfg), sample=flags.p9_sample,
                                                   verify_cap=verify, source_sha256=sources)
            return plan

        with patch.object(layout_server, "servers", servers):
            return original_main()

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys,"argv",[sys.argv[0],*internal_args]))
            stack.enter_context(patch.object(layout_server,"main",intercept_main))
            if arrival=="bursty":
                from ..sd_pdv_phase7.test_contracts import BurstyRandom
                stack.enter_context(patch.object(layout_server.native,"random",SimpleNamespace(Random=BurstyRandom)))
            pinned.main()
    finally:
        if out.is_dir():
            bundle = out/"phase9_source"
            bundle.mkdir()
            for name,payload in payloads.items():
                with (bundle/name).open("xb") as stream:
                    stream.write(payload)
            write(out/"phase9_policy.json", dict(args=list(argv), config=asdict(configuration),
                  sample_every=flags.p9_sample, cuda_sample=flags.p9_cuda_sample, verify_cap=flags.p9_verify_cap,
                  producer=flags.p9_producer, source_sha256=sources, decision_tag=flags.p9_decision_tag,
                  declared_arrival=arrival,
                  selection_lock_sha256=decision_digest))


if __name__ == "__main__":
    main()
