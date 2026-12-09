"""Controlled P versus independent Draft replay with both models resident."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic

import aiohttp

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..pd_prefill_acceleration_composability.pcp.run_native import available, ready, save, stop
from .config import DRAFTS, TARGET_REPO, snapshot


async def tests(a, rows, urls):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=120)) as session:
        async def trial(roles, tag):
            start = monotonic() + .2
            calls = []
            for role in roles:
                qps = a.p_qps if role == "P" else a.d_qps
                for i, row in enumerate(rows[role]):
                    calls.append(bench.timed_request(session, role, row, i, start+i/qps,
                                                    [urls[role]], [], [], tag))
            data = await asyncio.gather(*calls)
            grouped = {role: [row for row in data if row["emitter_target"] == urls[role]]
                       for role in roles}
            return {role: dict(
                offered=len(r), ok=sum(x["status"] == "OK" for x in r),
                e2e_ms=bench.quantiles([(x["done"] - x["scheduled"]) * 1000 for x in r if x["status"] == "OK"]),
                sent_to_done_ms=bench.quantiles([(x["done"] - x["sent"]) * 1000 for x in r if x["status"] == "OK"]),
                rows=r) for role, r in grouped.items()}

        # Populate matching Draft prefix state before the trials.
        for i, row in enumerate(rows["D"]):
            done = await bench.timed_request(session, "D", {**row, "output_tokens": 1}, i,
                                             monotonic(), [urls["D"]], [], [], "prefill-draft")
            if done["status"] != "OK":
                raise RuntimeError(done["error"])
        before = {}
        after = {}
        for role in ("P", "D"):
            before[role] = (await trial([role], "isolated-before-" + role))[role]
        concurrent = await trial(["P", "D"], "concurrent")
        for role in ("D", "P"):
            after[role] = (await trial([role], "isolated-after-" + role))[role]
    return dict(evidence="OFFLINE_REPLAY", intervention="Live independent request generators",
                before=before, concurrent=concurrent, after=after)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool-p", type=Path, required=True)
    p.add_argument("--pool-d", type=Path, required=True)
    p.add_argument("--target-trace", type=Path, required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--p-qps", type=float, default=1.75)
    p.add_argument("--d-qps", type=float, default=2.0)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    gpu = available([a.gpu])[a.gpu]
    prefills = json.loads(a.pool_p.read_text())["rows"][8:8+a.n]
    drows = {r["id"]: r for r in json.loads(a.pool_d.read_text())["rows"]}
    histories = json.loads(a.target_trace.read_text())["rows"]
    drafts = []
    for r in histories[:a.n]:
        prompt = drows[r["id"]]["prompt"] + r["output_ids"][:48]
        drafts.append(dict(id=r["id"], prompt=prompt, output_tokens=5, natural=False))
    rows = {"P": [{**r, "output_tokens": 1, "natural": False} for r in prefills], "D": drafts}
    if len(prefills) != a.n or len(drafts) != a.n:
        p.error("source pools do not have the requested matched blocks")
    plans, urls = {}, {}
    for i, role in enumerate(("P", "D")):
        model = TARGET_REPO if role == "P" else DRAFTS["draft_model"]
        urls[role] = f"http://127.0.0.1:{a.port+i}"
        plans[role] = [sys.executable, "-B", "-m", "vllm.entrypoints.cli.main", "serve",
                       str(snapshot(model)), "--host", "127.0.0.1", "--port", str(a.port+i),
                       "--served-model-name", role, "--dtype", "bfloat16", "--tensor-parallel-size", "1",
                       "--max-model-len", "18432" if role == "P" else "4096",
                       "--gpu-memory-utilization", ".53" if role == "P" else ".22",
                       "--kv-cache-memory-bytes", str((12 if role == "P" else 6) << 30),
                       "--max-num-seqs", "32", "--max-num-batched-tokens", "8192",
                       "--enable-chunked-prefill",
                       "--no-enable-prefix-caching" if role == "P" else "--enable-prefix-caching"]
    save(a.out / "plan.json", dict(gpu=int(a.gpu), uuid=gpu, servers=plans, pools=vars(a) | {
        "out": str(a.out), "pool_p": str(a.pool_p), "pool_d": str(a.pool_d),
        "target_trace": str(a.target_trace)}))
    def stopped(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stopped)
    procs = {}
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=gpu, VLLM_USE_V2_MODEL_RUNNER="1",
                            HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS="2",
                            MAX_JOBS="2", TORCHINDUCTOR_COMPILE_THREADS="2",
                            PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"])
    try:
        with ExitStack() as stack:
            for role, cmd in plans.items():
                log = stack.enter_context((a.out/f"{role}.log").open("xb"))
                procs[urls[role]] = subprocess.Popen(cmd, env=env, stdout=log,
                                                      stderr=subprocess.STDOUT, start_new_session=True)
                ready({urls[role]: procs[urls[role]]}, monotonic()+240)
            result = asyncio.run(tests(a, rows, urls))
            save(a.out/"result.json", result)
            print({phase: {role: vals["e2e_ms"] for role, vals in arm.items()}
                   for phase, arm in result.items() if phase in ("before", "concurrent", "after")}, flush=True)
    finally:
        stop(list(procs.values()))


if __name__ == "__main__":
    main()
