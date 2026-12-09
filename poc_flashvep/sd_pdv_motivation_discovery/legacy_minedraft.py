"""Use the released MineDraft plugin in its own vLLM 0.9.2 environment."""

import argparse
import asyncio
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, time

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..pd_prefill_acceleration_composability.pcp.run_native import available, ready, save, stop
from .config import DRAFTS, MODEL_ALIAS, TARGET_REPO, WORKLOADS, snapshot
from .serve import cohort


async def legacy_request(session, model, row, i, scheduled, agg, prefill, decode, tag):
    if prefill or decode:
        raise ValueError("The legacy baseline runs one colocated Target engine per replica")
    await asyncio.sleep(max(0, scheduled - monotonic()))
    url = agg[i % len(agg)]
    result = dict(id=row["id"], prompt_sha256=row["prompt_sha256"],
                  input_tokens=len(row["prompt"]), expected_output_tokens=row["output_tokens"],
                  scheduled=scheduled, sent=monotonic(), output_ids=[], token_times=[],
                  delivery_chunks=[], status="FAILED")
    payload = bench.completion_body(model, row)
    payload.pop("return_token_ids")
    # v0.9.2 exposes exact IDs through the legacy logprobs wire format.
    payload.update(logprobs=1, return_tokens_as_token_ids=True)
    try:
        async with session.post(url + "/v1/completions", json=payload) as response:
            response.raise_for_status()
            async for line in response.content:
                now = monotonic()
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    result["sse_done"] = True
                    break
                event = json.loads(raw)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage") is not None:
                    result["usage"] = event["usage"]
                for item in event.get("choices", ()):
                    if item.get("finish_reason"):
                        result["finish_reason"] = item["finish_reason"]
                    strings = (item.get("logprobs") or {}).get("tokens", ())
                    ids = [int(token.removeprefix("token_id:")) for token in (strings or ())]
                    if ids:
                        result["output_ids"].extend(ids)
                        result["token_times"].extend([now] * len(ids))
                        result["delivery_chunks"].append(len(ids))
        num = len(result["output_ids"])
        if not result.get("sse_done") or not result.get("finish_reason"):
            raise RuntimeError("Missing legacy stream completion")
        if result.get("usage", {}).get("completion_tokens") != num or not 1 <= num <= row["output_tokens"]:
            raise RuntimeError(f"Legacy committed-token accounting mismatch: {num}")
        if not row.get("natural") and num != row["output_tokens"]:
            raise RuntimeError("Fixed output length was not preserved")
        result["status"] = "OK"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    result["done"] = monotonic()
    return result


def run(a, arm, port):
    out = a.out / arm
    out.mkdir(parents=True)
    parallel, is_ar = arm == "minedraft", arm == "legacy_ar"
    uuids = available(a.gpus)
    rank_sets = [a.gpus] if parallel else [[g] for g in a.gpus]
    plan = []
    for i, gpus in enumerate(rank_sets):
        command = [sys.executable, "-B", "-m", "vllm.entrypoints.cli.main", "serve",
                   str(snapshot(TARGET_REPO)), "--host", "127.0.0.1", "--port", str(port+i),
                   "--served-model-name", MODEL_ALIAS, "--dtype", "bfloat16",
                   "--tensor-parallel-size", str(len(gpus)), "--enforce-eager",
                   "--disable-async-output-proc", "--no-enable-chunked-prefill",
                   "--max-model-len", str(a.context), "--max-num-batched-tokens", str(a.context),
                   "--max-num-seqs", "32", "--gpu-memory-utilization", "0.65",
                   "--num-gpu-blocks-override", str(a.gpu_blocks)]
        if not is_ar:
            command.extend(["--speculative-config", json.dumps(dict(
                method="draft_model", model=str(snapshot(DRAFTS["draft_model"])),
                draft_tensor_parallel_size=1, num_speculative_tokens=a.k,
                is_parallel=parallel, force_pearl=False, tetris=False,
                disable_logprobs=False,
            ))])
        plan.append(dict(role="agg", gpu=int(gpus[0]), visible=list(map(int, gpus)),
                         url=f"http://127.0.0.1:{port+i}", cmd=command,
                         env=dict(CUDA_VISIBLE_DEVICES=",".join(gpus), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                  HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                                  VLLM_USE_V1="0", VLLM_PLUGINS="minedraft" if not is_ar else "",
                                  VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="2")))
    save(out / "plan.json", dict(arm=arm, servers=plan, gpu_uuids=uuids,
         versions={pkg: version(pkg) for pkg in
         ("vllm", "torch", "minedraft", "transformers")}, method="draft_model", k=a.k))
    processes = {}
    start = monotonic()
    try:
        with ExitStack() as stack:
            for j, server in enumerate(plan):
                log = stack.enter_context((out / f"server{j}.log").open("xb"))
                processes[server["url"]] = subprocess.Popen(
                    server["cmd"], env=os.environ | server["env"], start_new_session=True,
                    stdout=log, stderr=subprocess.STDOUT)
            ready(processes, start + 240)
            save(out / "gpu_processes.json", dict(time=time(), rows=subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                 "--format=csv,noheader"], text=True).splitlines()))
            for j, name in enumerate(a.workloads.split(",")):
                src = json.loads((a.pools / f"{name}.{a.split}.json").read_text())
                if a.cap:
                    for row in src["rows"]:
                        row["output_tokens"] = min(row["output_tokens"], a.cap)
                data = asyncio.run(cohort(a, plan, src, a.seed, WORKLOADS[name][2], a.n, a.warm))
                data.update(method="legacy_ar" if is_ar else "minedraft" if parallel else "legacy_sd",
                            k=0 if is_ar else a.k, layout="pv_d" if parallel else "agg", arm=arm,
                            status=("CUSTOM_ONLINE_MEASURED" if data["summary"] and not a.cap
                                    else "CORRECTNESS_ONLY" if data["summary"] else data["status"]),
                            legacy_logprobs_wire=True, commit_contract="Greedy only")
                save(out / f"{j:02d}_{name}_0.json", data)
                print(arm, name, data["status"], data["summary"], flush=True)
    finally:
        stop(list(processes.values()))
        save(out / "cleanup.json", dict(wall_s=monotonic()-start, ended_epoch=time()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pools", type=Path, required=True)
    p.add_argument("--arms", default="minedraft,legacy_sd,legacy_ar")
    p.add_argument("--workloads", default="w3")
    p.add_argument("--split", default="screen")
    p.add_argument("--arrival", default="poisson")
    p.add_argument("--seed", type=int, default=762198)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--warm", type=int, default=8)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--context", type=int, default=18432)
    p.add_argument("--gpu-blocks", type=int, default=4096)
    a = p.parse_args()
    a.gpus = a.gpus.split(",")
    if len(set(a.gpus)) != 2 or len(a.gpus) != 2 or not set(a.gpus) <= set(map(str, range(8))):
        p.error("provide two distinct leased GPUs")
    bench.timed_request = legacy_request

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    for i, arm in enumerate(a.arms.split(",")):
        if arm not in ("minedraft", "legacy_sd", "legacy_ar"):
            p.error("unknown legacy arm")
        run(a, arm, a.port + 20 * i)


if __name__ == "__main__":
    main()
