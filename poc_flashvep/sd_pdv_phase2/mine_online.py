"""Drive the official MineDraft asynchronous engine with timestamped arrivals."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from time import monotonic, time

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import build_async_engine_client_from_engine_args
from vllm.sampling_params import RequestOutputKind

from ..pd_prefill_acceleration_composability.pcp.run_native import save
from ..sd_pdv_motivation_discovery.config import DRAFTS, TARGET_REPO, snapshot, SLO
from ..sd_pdv_motivation_discovery.serve import summarize


def make(a, arm):
    spec = None if arm == "ar" else dict(
        method="draft_model", model=str(snapshot(DRAFTS["draft_model"])),
        draft_tensor_parallel_size=1, num_speculative_tokens=a.k,
        is_parallel=arm == "mine", force_pearl=False, tetris=False,
        disable_logprobs=not a.bad_logprobs_path,
    )
    return AsyncEngineArgs(
        model=str(snapshot(TARGET_REPO)), dtype="bfloat16", enforce_eager=True,
        tensor_parallel_size=2 if arm == "mine" else 1,
        disable_async_output_proc=True, max_model_len=a.context,
        max_num_batched_tokens=a.context, max_num_seqs=32, gpu_memory_utilization=.65,
        num_gpu_blocks_override=a.gpu_blocks, enable_chunked_prefill=False,
        speculative_config=spec, disable_log_requests=True,
    )


async def run(a, engines, src):
    async def generate(row, index, scheduled, tag, cap):
        await asyncio.sleep(max(0, scheduled - monotonic()))
        max_tokens = min(cap, row["output_tokens"]) if cap else row["output_tokens"]
        status = "FAILED"
        rid = f"{tag}-{index}"
        sent = monotonic()
        ids, times, chunks = [], [], []
        finish = error = None
        try:
            async with asyncio.timeout(a.timeout):
                params = SamplingParams(temperature=0, max_tokens=max_tokens,
                                        ignore_eos=not row.get("natural", False),
                                        seed=17,
                                        output_kind=RequestOutputKind.DELTA, detokenize=False)
                async for result in engines[index%len(engines)].generate({"prompt_token_ids": row["prompt"]},
                                                    params, rid):
                    now = monotonic()
                    item = result.outputs[0]
                    if item.token_ids:
                        ids.extend(item.token_ids)
                        times.extend([now]*len(item.token_ids))
                        chunks.append(len(item.token_ids))
                    if result.finished:
                        finish = item.finish_reason
                if not ids or finish is None or (params.ignore_eos and len(ids) != max_tokens):
                    raise ValueError(f"Invalid completion: {len(ids)}/{max_tokens}, {finish}")
                status = "OK"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return dict(id=row["id"], prompt_sha256=row["prompt_sha256"], output_ids=ids,
                    token_times=times, delivery_chunks=chunks, scheduled=scheduled, sent=sent, emitter_send=sent,
                    done=monotonic(), status=status, finish_reason=finish, error=error,
                    expected_output_tokens=max_tokens, input_tokens=len(row["prompt"]))

    rows = src["rows"]
    warms = await asyncio.gather(*(generate(row, i, monotonic()+.15+.15*(i//2), "warm", 32)
                                   for i, row in enumerate(rows[:a.warm])))
    if any(r["status"] != "OK" for r in warms):
        return dict(status="BLOCKED_WARMUP", warmups=warms, rows=[], summary=None)
    arrivals = [0.]
    rng = random.Random(a.seed)
    offered = rows[a.warm:a.warm+a.n]
    if len(offered) != a.n:
        raise ValueError("Manifest is shorter than n + warm")
    for _ in offered[1:]:
        arrivals.append(arrivals[-1]+(rng.expovariate(a.qps) if a.arrival == "poisson" else 1/a.qps))
    start = monotonic()+.2
    done = await asyncio.gather(*(generate(row, i, start+arrivals[i], "cohort", a.cap)
                                  for i, row in enumerate(offered)))
    summary = summarize(done, start)
    status = ("INCOMPLETE_ONLINE_ATTEMPT" if summary["completed"] != a.n
              else "CORRECTNESS_ONLY" if a.n < 64 else "CUSTOM_ONLINE_MEASURED")
    return dict(status=status,
                zero=start, rows=done, warmups=warms, summary=summary, slo=SLO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("mine", "sd", "ar"), default="mine")
    parser.add_argument("--bad-logprobs-path", action="store_true")
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--replicas",type=int,choices=(1,2),default=1)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--warm", type=int, default=8)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--qps", type=float, default=2.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--context", type=int, default=4608)
    parser.add_argument("--gpu-blocks", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=762198)
    parser.add_argument("--arrival", choices=("constant", "poisson"), default="poisson")
    parser.add_argument("--timeout", type=int, default=120)
    a = parser.parse_args()
    assigned=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if a.replicas==2 and (a.arm=="mine" or len(assigned)!=2 or a.in_process):
        parser.error("Legacy DP2 needs two visible devices and the process client")
    a.out.mkdir(parents=True)
    src = json.loads(a.pool.read_text())
    save(a.out / "plan.json", vars(a) | {"pool": str(a.pool), "out": str(a.out),
        "started": time(), "versions": {name: version(name) for name in ("vllm", "torch", "minedraft")}})
    async def experiment():
        async with AsyncExitStack() as stack:
            engines=[]
            original=os.environ.get("CUDA_VISIBLE_DEVICES")
            try:
                for i in range(a.replicas):
                    if a.replicas==2:
                        os.environ["CUDA_VISIBLE_DEVICES"]=assigned[i]
                    engine=await stack.enter_async_context(build_async_engine_client_from_engine_args(
                        make(a,a.arm),a.in_process))
                    engines.append(engine)
            finally:
                if original is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"]=original
            data=await run(a,engines,src)
            data["engine_type"]=type(engines[0]).__name__
            return data
    result = asyncio.run(experiment())
    result.update(method=a.arm, layout="pv_d" if a.arm == "mine" else "agg" if a.replicas==2 else "single",
                  ingress="async_engine_api", qps=a.qps, arrival=a.arrival, workload=src["workload"])
    save(a.out / "result.json", result)
    print(result["status"], [row["status"] for row in result["rows"]], flush=True)


if __name__ == "__main__":
    main()
